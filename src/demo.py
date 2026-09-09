import argparse
import os

import torch
from jinja2 import Template
from PIL import Image
from transformers import (
    AutoConfig,
    AutoModelForImageTextToText,
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    Qwen3VLForConditionalGeneration
)

IMAGE_TOKEN = "<image>"
COT_TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "format_prompt", "rl_cot.jinja")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--images", type=str, nargs="*", default=[])
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--cot", action="store_true",
                        help="Wrap the question in the reasoning prompt used by the reason models")
    parser.add_argument("--attn_implementation", type=str, default=None)
    parser.add_argument("--max_pixels", type=int, default=128 * 28 * 28)
    parser.add_argument("--min_pixels", type=int, default=16 * 28 * 28)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--top_k", type=int, default=None)
    return parser.parse_args()


def apply_cot_template(text, template_file=COT_TEMPLATE):
    with open(template_file, encoding="utf-8") as f:
        format_prompt = f.read()
    format_prompt = Template(format_prompt.strip())

    return format_prompt.render(content=text + "\n")


def build_messages(text, image_paths):
    images = [Image.open(path).convert("RGB") for path in image_paths]
    chunks = text.split(IMAGE_TOKEN)

    content = []
    if len(chunks) == 1:
        content += [{"type": "image", "image": image} for image in images]
        content.append({"type": "text", "text": text})
    else:
        if len(chunks) - 1 != len(images):
            raise ValueError(f"{len(chunks) - 1} '{IMAGE_TOKEN}' markers but {len(images)} images")
        for i, chunk in enumerate(chunks):
            if chunk:
                content.append({"type": "text", "text": chunk})
            if i < len(images):
                content.append({"type": "image", "image": images[i]})

    return [{"role": "user", "content": content}]


def load_model(args):
    model_kwargs = dict(
        device_map="auto",
        dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
    )
    model_type = AutoConfig.from_pretrained(args.model_name_or_path).model_type
    if model_type == "qwen2_5_vl":
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model_name_or_path, **model_kwargs)
    elif model_type.startswith("qwen3_vl"):
        model = Qwen3VLForConditionalGeneration.from_pretrained(args.model_name_or_path, **model_kwargs)
    else:
        model = AutoModelForImageTextToText.from_pretrained(args.model_name_or_path, **model_kwargs)
    model.eval()

    processor = AutoProcessor.from_pretrained(
        args.model_name_or_path,
        use_fast=True,
        max_pixels=args.max_pixels,
        min_pixels=args.min_pixels,
    )
    return model, processor


def generate(model, processor, messages, args):
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device, dtype=torch.bfloat16)

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            do_sample=args.temperature is not None,
        )

    trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)]
    return processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]


def main():
    args = parse_args()
    model, processor = load_model(args)
    text = apply_cot_template(args.text) if args.cot else args.text
    messages = build_messages(text, args.images)
    print(generate(model, processor, messages, args))


if __name__ == "__main__":
    main()
