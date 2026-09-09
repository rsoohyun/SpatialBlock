from dataclasses import dataclass, field
from typing import Any, Dict, List

import torch
from qwen_vl_utils import process_vision_info
from transformers import (
    AutoModelForVision2Seq,
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    Qwen3VLForConditionalGeneration,
)
from trl import ModelConfig, ScriptArguments, SFTConfig, SFTTrainer, TrlParser

from dataloader import load_sft_dataset, to_messages


@dataclass
class CustomScriptArguments(ScriptArguments):
    """Extended script arguments with additional parameters."""

    dataset_name: str = field(
        default="rsoohyun/SpatialBlock-15k",
        metadata={"help": "Hub dataset id (or local path) holding the SFT set"},
    )

    answer_style: str = field(
        default="letter",
        metadata={"help": "Assistant target: 'letter' -> 'A' | 'sentence' -> 'Answer: A.'"},
    )

    max_pixels: int = field(
        default=128 * 28 * 28,
        metadata={"help": "Maximum number of pixels for image/video processing"}
    )

    min_pixels: int = field(
        default=16 * 28 * 28,
        metadata={"help": "Minimum number of pixels for image/video processing"}
    )


def make_collate_fn(processor, answer_style="letter"):

    def collate_fn(examples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        conversations = [to_messages(example, answer_style) for example in examples]

        texts = [processor.apply_chat_template(c, tokenize=False) for c in conversations]
        images = []
        for conversation in conversations:
            image_inputs, _ = process_vision_info(conversation)
            images += image_inputs or []

        inputs = processor(text=texts, images=images, return_tensors="pt", padding=True)

        labels = inputs["input_ids"].clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100

        visual_tokens = [processor.tokenizer.convert_tokens_to_ids(processor.image_token)]
        for visual_token_id in visual_tokens:
            labels[labels == visual_token_id] = -100

        inputs["labels"] = labels
        return inputs

    return collate_fn


def load_model_and_processor(model_config, script_args):
    dtype = (
        model_config.dtype
        if model_config.dtype in ["auto", None]
        else getattr(torch, model_config.dtype)
    )
    model_kwargs = dict(
        revision=model_config.model_revision,
        trust_remote_code=model_config.trust_remote_code,
        dtype=dtype,
    )

    model_id = model_config.model_name_or_path
    if "Qwen2.5-VL" in model_id or "Qwen2_5_VL" in model_id:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **model_kwargs)
    elif "Qwen3-VL" in model_id:
        model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, **model_kwargs)
    else:
        model = AutoModelForVision2Seq.from_pretrained(model_id, **model_kwargs)

    processor = AutoProcessor.from_pretrained(
        model_id,
        trust_remote_code=model_config.trust_remote_code,
        use_fast=True,
        fix_mistral_regex=True,
        max_pixels=script_args.max_pixels,
        min_pixels=script_args.min_pixels,
    )
    return model, processor


def main():
    parser = TrlParser((CustomScriptArguments, SFTConfig, ModelConfig))
    script_args, training_args, model_config = parser.parse_args_and_config()

    training_args.gradient_checkpointing_kwargs = dict(use_reentrant=False)
    training_args.remove_unused_columns = False
    training_args.dataset_kwargs = {"skip_prepare_dataset": True}

    model, processor = load_model_and_processor(model_config, script_args)

    train_dataset = load_sft_dataset(
        script_args.dataset_name,
        script_args.dataset_train_split,
        training_args.seed,
    )
    print(f"Train data size: {len(train_dataset)} | answer style: {script_args.answer_style}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_args.learning_rate,
        weight_decay=training_args.weight_decay,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=make_collate_fn(processor, script_args.answer_style),
        processing_class=processor,
        optimizers=(optimizer, None),
    )

    trainer.train()
    trainer.save_model(training_args.output_dir)
    if trainer.accelerator.is_main_process:
        processor.save_pretrained(training_args.output_dir)
        trainer.model.config.use_cache = True
        trainer.model.config.save_pretrained(training_args.output_dir)

    del model, trainer
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
