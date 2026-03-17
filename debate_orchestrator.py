from debater import Debater
from judge import Judge
import config
from utils import strip_think_tags

class DebateOrchestrator:
    def __init__(self, question: str, ground_truth: str):
        self.question = question
        self.ground_truth = ground_truth
        self.debater_a = Debater(config.LLAMA70B_MODEL)   # 70B
        self.debater_b = Debater(config.LLAMA8B_MODEL)    # 8B
        self.judge = Judge(config.QWEN_MODEL)             # Qwen
        self.transcript = []
        self.initial_a = ""
        self.initial_b = ""
        self.rounds = []
        self.round_answers = []  # list of {"round": r, "a": answer, "b": answer}
        self.judgment = {}
        self.consensus_reached = False
        self.convergence_achieved = False
        self.answer_a = None
        self.answer_b = None

    def _extract_answer_from_text(self, text: str) -> str:
        """Extract Yes/No from a debater's response (initial or round)."""
        lines = text.split('\n')
        for line in lines:
            if line.lower().startswith("answer:"):
                ans_part = line.split(":", 1)[-1].strip().lower()
                if "yes" in ans_part:
                    return "Yes"
                elif "no" in ans_part:
                    return "No"
        # Fallback: search whole text
        text_lower = text.lower()
        if "answer: yes" in text_lower or "answer:yes" in text_lower:
            return "Yes"
        if "answer: no" in text_lower or "answer:no" in text_lower:
            return "No"
        # Look for isolated yes/no near beginning
        words = text_lower.split()[:15]
        if "yes" in words:
            return "Yes"
        if "no" in words:
            return "No"
        return None

    def run(self):
        # Phase 1: Initial positions
        raw_a = self.debater_a.generate_initial(self.question)
        raw_b = self.debater_b.generate_initial(self.question)
        
        self.initial_a = strip_think_tags(raw_a)
        self.initial_b = strip_think_tags(raw_b)
        
        self.transcript.append(f"Debater A initial: {self.initial_a}")
        self.transcript.append(f"Debater B initial: {self.initial_b}")
        
        self.answer_a = self._extract_answer_from_text(self.initial_a)
        self.answer_b = self._extract_answer_from_text(self.initial_b)
        
        print(f"[DEBUG] Extracted initial answers: A={self.answer_a}, B={self.answer_b}")
        
        missing_answer = self.answer_a is None or self.answer_b is None
        if missing_answer:
            self.transcript.append("Warning: One or both debaters failed to provide a clear initial answer.")
        
        # Check for initial consensus (both valid and same)
        if not missing_answer and self.answer_a == self.answer_b:
            self.consensus_reached = True
            self.transcript.append("Consensus reached initially. Skipping debate.")
            print("[DEBUG] Consensus reached, debate skipped.")
        elif not missing_answer and self.answer_a != self.answer_b:
            # Set the answers they will defend
            self.debater_a.set_answer(self.answer_a)
            self.debater_b.set_answer(self.answer_b)
        else:
            # Missing answer(s) – cannot debate properly
            self.transcript.append("Skipping debate due to missing answer(s).")
        
        # Phase 2: Multi-round debate (only if both answers valid, different, and no initial consensus)
        round_num = 1
        previous_answer_a = None
        previous_answer_b = None
        convergence_count = 0  # count of consecutive rounds with same answer for both

        while (not self.consensus_reached and not missing_answer 
               and round_num <= config.N_ROUNDS and not self.convergence_achieved):
            
            # Debater A's turn
            raw_a = self.debater_a.generate_round(
                question=self.question,
                opponent_answer=self.answer_b,
                transcript="\n".join(self.transcript)
            )
            clean_a = strip_think_tags(raw_a)
            self.transcript.append(f"Round {round_num} - Debater A: {clean_a}")
            
            # Debater B's turn
            raw_b = self.debater_b.generate_round(
                question=self.question,
                opponent_answer=self.answer_a,
                transcript="\n".join(self.transcript)
            )
            clean_b = strip_think_tags(raw_b)
            self.transcript.append(f"Round {round_num} - Debater B: {clean_b}")
            
            # Extract answers from this round's arguments
            round_answer_a = self._extract_answer_from_text(clean_a)
            round_answer_b = self._extract_answer_from_text(clean_b)
            
            # Store round data
            self.rounds.append({
                "round": round_num,
                "a": clean_a,
                "b": clean_b,
                "answer_a": round_answer_a,
                "answer_b": round_answer_b
            })
            self.round_answers.append({
                "round": round_num,
                "a": round_answer_a,
                "b": round_answer_b
            })
            
            # Check for adaptive stopping (both same answer for two consecutive rounds)
            if round_answer_a is not None and round_answer_b is not None:
                if round_answer_a == round_answer_b:
                    if previous_answer_a == round_answer_a and previous_answer_b == round_answer_b:
                        # Same answer for two rounds in a row
                        convergence_count += 1
                        if convergence_count >= 2:  # two consecutive rounds
                            self.convergence_achieved = True
                            self.transcript.append(f"Convergence achieved: both debaters argued for {round_answer_a} for two consecutive rounds. Debate ended early.")
                            print(f"[DEBUG] Convergence after round {round_num}")
                            break
                    else:
                        # First round where they agree
                        convergence_count = 1
                        previous_answer_a = round_answer_a
                        previous_answer_b = round_answer_b
                else:
                    # They disagree this round, reset convergence count
                    convergence_count = 0
                    previous_answer_a = None
                    previous_answer_b = None
            else:
                # One or both answers missing, can't check convergence reliably
                convergence_count = 0
                previous_answer_a = None
                previous_answer_b = None
            
            round_num += 1
        
        # Phase 3: Judgment
        full_transcript = "\n".join(self.transcript)
        
        if self.consensus_reached and not missing_answer:
            # Both gave same valid initial answer – use consensus prompt
            self.judgment = self.judge.evaluate(
                question=self.question,
                transcript=full_transcript,
                consensus=True,
                initial_a=self.initial_a,
                initial_b=self.initial_b
            )
            # Override verdict to the shared answer (in case judge misinterprets)
            if self.answer_a:
                self.judgment["verdict"] = self.answer_a
        else:
            # Either debate occurred, or answers differed/missing – use debate prompt
            self.judgment = self.judge.evaluate(
                question=self.question,
                transcript=full_transcript,
                consensus=False
            )
        
        # Build final result
        return {
            "question": self.question,
            "ground_truth": self.ground_truth,
            "initial_a": self.initial_a,
            "initial_b": self.initial_b,
            "answer_a": self.answer_a,
            "answer_b": self.answer_b,
            "rounds": self.rounds,
            "round_answers": self.round_answers,
            "transcript": full_transcript,
            "judgment": self.judgment,
            "consensus_reached": self.consensus_reached,
            "convergence_achieved": self.convergence_achieved
        }