import argparse
import os

import unsloth
from transformers import set_seed

from dataloader import load_sft_dataset, to_messages


class MessagesCollator:
    def __init__(self, base_collator, answer_style="sentence"):
        self.base_collator = base_collator
        self.answer_style = answer_style

    def __call__(self, examples):
        return self.base_collator(
            [{"messages": to_messages(example, self.answer_style)} for example in examples]
        )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, default="unsloth/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--dataset_name", type=str, default="rsoohyun/SpatialBlock-15k")
    parser.add_argument("--dataset_split", type=str, default="train")
    parser.add_argument("--answer_style", type=str, default="sentence", choices=["letter", "sentence"],
                        help="Assistant target: 'letter' -> 'A' | 'sentence' -> 'Answer: A.'")
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_epochs", type=float, default=1)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--accum_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--scheduler", type=str, default="linear")
    parser.add_argument("--warmup", type=float, default=0.1,
                        help="<1 is a ratio of total steps, >=1 is a step count")
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_seq_length", type=int, default=4096)
    parser.add_argument("--save_steps", type=int, default=None)
    parser.add_argument("--logging_steps", type=int, default=5)

    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=8)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--freeze_vision", action="store_true")
    parser.add_argument("--freeze_language", action="store_true")
    parser.add_argument("--load_in_4bit", action="store_true")

    parser.add_argument("--wandb", action="store_true",
                        help="Log to W&B (configure WANDB_PROJECT / WANDB_ENTITY / WANDB_API_KEY yourself)")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.freeze_vision and args.freeze_language:
        raise ValueError("Nothing left to train: --freeze_vision and --freeze_language are both set.")

    from trl import SFTConfig, SFTTrainer
    from unsloth import FastVisionModel
    from unsloth.trainer import UnslothVisionDataCollator

    set_seed(args.seed)

    model, tokenizer = FastVisionModel.from_pretrained(
        args.model_name_or_path,
        load_in_4bit=args.load_in_4bit,
        use_gradient_checkpointing="unsloth",
        return_logits=True,
        device_map="auto",
    )

    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=not args.freeze_vision,
        finetune_language_layers=not args.freeze_language,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        random_state=args.seed,
        use_rslora=False,
        loftq_config=None,
    )
    model.print_trainable_parameters()

    train_dataset = load_sft_dataset(
        args.dataset_name,
        args.dataset_split,
        args.seed
    )
    print(f"Train data size: {len(train_dataset)} | answer style: {args.answer_style}")

    collator = MessagesCollator(
        UnslothVisionDataCollator(model, tokenizer, max_seq_length=args.max_seq_length),
        answer_style=args.answer_style,
    )

    steps_per_epoch = max(1, len(train_dataset) // (args.batch_size * args.accum_size))
    warmup_steps = int(steps_per_epoch * args.warmup) if args.warmup < 1 else int(args.warmup)
    save_steps = args.save_steps or max(1, warmup_steps // 2)

    sft_config = dict(
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.accum_size,
        warmup_steps=warmup_steps,
        learning_rate=args.lr,
        lr_scheduler_type=args.scheduler,
        weight_decay=args.weight_decay,
        optim="adamw_8bit",
        logging_steps=args.logging_steps,
        save_steps=save_steps,
        seed=args.seed,
        output_dir=args.output_dir,
        report_to="wandb" if args.wandb else "none",
        run_name=os.path.basename(args.output_dir.rstrip("/")),
        remove_unused_columns=False,
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
    )
    if args.max_steps:
        sft_config["max_steps"] = args.max_steps
    else:
        sft_config["num_train_epochs"] = args.num_epochs

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=collator,
        train_dataset=train_dataset,
        args=SFTConfig(**sft_config),
    )

    train_result = trainer.train()
    metrics = train_result.metrics
    metrics["train_samples"] = len(train_dataset)
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Model saved to {args.output_dir}")


if __name__ == "__main__":
    main()
