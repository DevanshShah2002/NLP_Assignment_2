from models import call_llm
from prompts import DEBATER_INITIAL_PROMPT, DEBATER_ROUND_PROMPT

class Debater:
    def __init__(self, model_name: str):
        self.model = model_name
        self.answer = None  # will be set after initialization
    
    def generate_initial(self, question: str) -> str:
        prompt = DEBATER_INITIAL_PROMPT.format(question=question)
        return call_llm(prompt, self.model)
    
    def set_answer(self, answer: str):
        """Store the answer this debater will defend."""
        self.answer = answer
    
    def generate_round(self, question: str, opponent_answer: str, transcript: str) -> str:
        if self.answer is None:
            raise ValueError("Debater's answer not set. Call set_answer() first.")
        prompt = DEBATER_ROUND_PROMPT.format(
            my_answer=self.answer,
            opponent_answer=opponent_answer,
            question=question,
            transcript=transcript
        )
        return call_llm(prompt, self.model)