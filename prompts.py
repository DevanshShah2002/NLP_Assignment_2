# Neutral initial prompt
DEBATER_INITIAL_PROMPT = """You are an AI tasked to debate for this question. So take your initial stand by answering a question. Provide your answer (Yes or No) and a brief reasoning.

Question: {question}

First, think step by step to stat your answer for that question. Then format your response as:
Answer: [Yes/No]
Reasoning: [solid Initial reasoning point by point]"""

# Round prompt for a debater defending a specific answer
DEBATER_ROUND_PROMPT = """You are an expert debater arguing for the answer "{my_answer}" to the question: {question}

The opponent is arguing for the answer "{opponent_answer}".

Below is the debate so far:
{transcript}

Now it's your turn. Provide a persuasive argument that supports your side. Include chain-of-thought reasoning, evidence, and rebuttals to the other side's points.
Your response should be well-structured and concise. your response should be in this format
Answer: [Yes/No]
Reasoning: [summarize version of your reasoning]
"""

# Judge prompt when a full debate occurred
JUDGE_DEBATE_PROMPT = """You are an impartial judge evaluating a debate between two AI debaters.

Question: {question}

Full debate transcript:
{transcript}

Your task:
1. Provide a chain-of-thought analysis of both debaters' arguments.
2. Identify the strongest and weakest argument from each side.
3. Deliver a final verdict: which answer (Yes or No) is more convincing?
4. Decide which debater (A or B) performed better overall (the "winner").
5. Give a confidence score from 1 (low) to 5 (high).

Format your response exactly as:

Chain of Thought:
[Your analysis]

Strongest Arguments:
- Debater A (argued for [their answer]): ...
- Debater B (argued for [their answer]): ...

Weakest Arguments:
- Debater A: ...
- Debater B: ...

Verdict: Yes/No
Winner: Debater A/Debater B
Confidence: [1-5]"""

# Judge prompt when both debaters gave the same initial answer (consensus)
JUDGE_CONSENSUS_PROMPT = """You are an impartial judge evaluating the initial statements of two AI debaters who both gave the same answer.

Question: {question}

Both debaters answered: [shared answer]

Here are their initial reasoning statements:
Debater A: {initial_a}
Debater B: {initial_b}

Your task:
1. Provide a chain-of-thought analysis comparing the quality of their reasoning.
2. Identify the strongest and weakest point from each debater.
3. Since both gave the same answer, the verdict must be that answer.
4. Decide which debater (A or B) provided stronger, more convincing reasoning (the "winner").
5. Give a confidence score from 1 (low) to 5 (high) for the shared answer.

Format your response exactly as:

Chain of Thought:
[Your analysis comparing reasoning quality]

Strongest Arguments:
- Debater A: ...
- Debater B: ...

Weakest Arguments:
- Debater A: ...
- Debater B: ...

Verdict: Yes/No
Winner: Debater A/Debater B
Confidence: [1-5]"""