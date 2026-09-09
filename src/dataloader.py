from datasets import load_dataset

IMAGE_TOKEN = "<image>"
ANSWER_STYLES = {
    "letter": "{answer}",             # "A"          -- full fine-tuning runs
    "sentence": "Answer: {answer}.",  # "Answer: A." -- LoRA runs
}


def load_sft_dataset(dataset_name, split="train", seed=42):
    return load_dataset(dataset_name, split=split).shuffle(seed=seed)

def to_messages(example, answer_style="letter"):
    if answer_style not in ANSWER_STYLES:
        raise ValueError(f"Unknown answer_style {answer_style!r}, expected one of {list(ANSWER_STYLES)}")

    chunks = example["problem"].split(IMAGE_TOKEN)
    images = example["images"]
    if len(chunks) - 1 != len(images):
        raise ValueError(f"{example.get('question_id', '?')}: {len(chunks) - 1} '{IMAGE_TOKEN}' markers but {len(images)} images")

    content = []
    for i, chunk in enumerate(chunks):
        if chunk:
            content.append({"type": "text", "text": chunk})
        if i < len(images):
            content.append({"type": "image", "image": images[i]})

    target = ANSWER_STYLES[answer_style].format(answer=example["answer"])
    return [
        {"role": "user", "content": content},
        {"role": "assistant", "content": [{"type": "text", "text": target}]},
    ]
