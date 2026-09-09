import argparse

from unsloth import FastVisionModel

import torch
from peft import PeftModel


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    return parser.parse_args()


def main():
    args = parse_args()

    model, tokenizer = FastVisionModel.from_pretrained(
        args.adapter_dir,
        load_in_4bit=False,
        device_map=None,
    )
    FastVisionModel.for_inference(model)

    if not isinstance(model, PeftModel):
        raise ValueError(f"No LoRA adapter found in {args.adapter_dir}")

    model = model.merge_and_unload()
    model.to(dtype=torch.bfloat16)

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Merged model saved to {args.output_dir}")


if __name__ == "__main__":
    main()
