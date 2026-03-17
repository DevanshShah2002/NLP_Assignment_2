from models import call_llm
from collections import Counter
from prompts import DEBATER_INITIAL_PROMPT
def compute_accuracy(results):
    correct = 0
    total = 0
    for res in results:
        if res["judgment"].get("verdict"):
            if res["judgment"]["verdict"].lower() == res["ground_truth"].lower():
                correct += 1
            total += 1
    return correct / total if total > 0 else 0

def baseline_direct_qa(questions, ground_truths, model):
    correct = 0
    for q, gt in zip(questions, ground_truths):
        prompt = DEBATER_INITIAL_PROMPT.format(position="answer", question=q)
        response = call_llm(prompt, model)
        # Simple extraction
        ans = None
        for line in response.split('\n'):
            if line.lower().startswith("answer:"):
                ans = line.split(":", 1)[-1].strip().lower()
                break
        if ans and (("yes" in ans and gt.lower() == "yes") or ("no" in ans and gt.lower() == "no")):
            correct += 1
    return correct / len(questions)

def baseline_self_consistency(questions, ground_truths, model, n_samples):
    correct = 0
    for idx, (q, gt) in enumerate(zip(questions, ground_truths)):
        print(f"Processing question {idx+1}/{len(questions)}")
        votes = []
        for s in range(n_samples):
            print(f"  Sample {s+1}/{n_samples}")
            prompt = DEBATER_INITIAL_PROMPT.format(position="answer", question=q)
            response = call_llm(prompt, model)
            ans = None
            for line in response.split('\n'):
                if line.lower().startswith("answer:"):
                    ans = line.split(":", 1)[-1].strip().lower()
                    break
            if ans:
                votes.append(ans)
        if votes:
            majority = Counter(votes).most_common(1)[0][0]
            if (majority == "yes" and gt.lower() == "yes") or (majority == "no" and gt.lower() == "no"):
                correct += 1
    return correct / len(questions)