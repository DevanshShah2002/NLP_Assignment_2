import json
import pandas as pd
from pathlib import Path
import re

def strip_think_tags(text: str) -> str:
    """Remove content inside <think>...</think> tags."""
    return re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()

def load_strategy_qa(filepath="strategyqa_train.json", n=100, seed=42):
    df = pd.read_json(filepath)
    sampled = df.sample(n, random_state=seed)
    questions = sampled['question'].tolist()
    answers = sampled['answer'].apply(lambda x: "Yes" if x else "No").tolist()
    return questions, answers

def save_log(debate_result, filename):
    Path("logs").mkdir(exist_ok=True)
    with open(f"logs/{filename}.json", "w") as f:
        json.dump(debate_result, f, indent=2)

def load_logs():
    logs = []
    for f in Path("logs").glob("*.json"):
        with open(f) as fp:
            logs.append(json.load(fp))
    return logs