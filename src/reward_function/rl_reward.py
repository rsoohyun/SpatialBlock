import re
from typing import Any

def format_reward(response: str) -> float:
    pattern = re.compile(
        r"<answer>[A-Za-z]</answer>$"
    )
    return 1.0 if pattern.search(response.strip()) else 0.0

def check_mc_answer(given_answer: str, ground_truth: str) -> bool:
    pattern = r'(?i)(?:the\s*(?:correct\s*)?answer\s*is\s*[:\s]*)*\s*\b([A-D])(?:\.|\b)'
    matches = re.findall(pattern, given_answer)

    answer_letter = matches[-1].upper() if matches else None

    if answer_letter == None : return False
    if answer_letter == ground_truth:
        return True
    else:
        return False

def length_reward(response_length, min_response_length=50, max_response_length=1024):
    if response_length > min_response_length and response_length < max_response_length:
        return 1.0
    else:
        return 0.0

def accuracy_reward(response: str, ground_truth: str) -> float:
    content_match = re.search(r"<answer>(.*?)</answer>", response)
    given_answer = content_match.group(1).strip() if content_match else response.strip()
    
    if ground_truth in ['A','B','C','D']:
        if check_mc_answer(given_answer, ground_truth):
            return 1.0
        else: return 0.0
    
    return 0.0

def compute_score(reward_input: dict[str, Any]) -> dict[str, float]:
    if not isinstance(reward_input, dict):
        raise ValueError("Please use `reward_type=sequential` for r1v reward function.")
    
    gt = reward_input["ground_truth"]

    format_score = format_reward(reward_input["response"])
    accuracy_score = accuracy_reward(reward_input["response"], gt)
    length_score = length_reward(reward_input['response_length'])

    overall_score = 0.33 * accuracy_score + 0.33 * format_score + 0.33 * length_score
    return {
        "overall": overall_score,
        "format": format_score,
        "accuracy": accuracy_score,
        "length" : length_score
    }
