from models import call_llm
from prompts import JUDGE_DEBATE_PROMPT, JUDGE_CONSENSUS_PROMPT
import config

class Judge:
    def __init__(self, model_name: str = config.QWEN_MODEL):
        self.model = model_name
    
    def evaluate(self, question: str, transcript: str, consensus: bool = False, initial_a: str = "", initial_b: str = "") -> dict:
        if consensus:
            prompt = JUDGE_CONSENSUS_PROMPT.format(
                question=question,
                initial_a=initial_a,
                initial_b=initial_b
            )
        else:
            prompt = JUDGE_DEBATE_PROMPT.format(
                question=question,
                transcript=transcript
            )
        response = call_llm(prompt, self.model)
        return self.parse_judge_response(response)
    
    def parse_judge_response(self, text: str) -> dict:
        lines = text.strip().split('\n')
        result = {
            "chain_of_thought": "",
            "strongest_args": {"pro": "", "con": ""},
            "weakest_args": {"pro": "", "con": ""},
            "verdict": None,
            "winner": None,
            "confidence": None
        }
        current_section = None
        for line in lines:
            if line.startswith("Chain of Thought:"):
                current_section = "cot"
            elif line.startswith("Strongest Arguments:"):
                current_section = "strong"
            elif line.startswith("Weakest Arguments:"):
                current_section = "weak"
            elif line.startswith("Verdict:"):
                result["verdict"] = line.replace("Verdict:", "").strip()
            elif line.startswith("Winner:"):
                result["winner"] = line.replace("Winner:", "").strip()
            elif line.startswith("Confidence:"):
                result["confidence"] = line.replace("Confidence:", "").strip()
            elif current_section == "cot":
                result["chain_of_thought"] += line + "\n"
            elif current_section == "strong":
                if "- Debater A" in line:
                    result["strongest_args"]["pro"] = line.split(":", 1)[-1].strip()
                elif "- Debater B" in line:
                    result["strongest_args"]["con"] = line.split(":", 1)[-1].strip()
            elif current_section == "weak":
                if "- Debater A" in line:
                    result["weakest_args"]["pro"] = line.split(":", 1)[-1].strip()
                elif "- Debater B" in line:
                    result["weakest_args"]["con"] = line.split(":", 1)[-1].strip()
        return result