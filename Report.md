# LLM Debate with Judge: A Multi-Agent Reasoning Study
**Author:** Devansh Shah

---

## 1. Methodology

This study implements a multi‑agent debate system, adapting protocols established by Irving et al. (2018) and Liang et al. (2024). The architecture relies on three distinct Large Language Models (LLMs):

* **Debater A:** Llama‑3.1‑70B‑Instruct‑custom
* **Debater B:** Llama‑3.1‑8B‑Instruct
* **Judge:** Qwen3‑8B

The debate pipeline operates across four sequential phases:

1. **Initialization:** Both debaters independently generate an initial "Yes" or "No" answer along with brief reasoning. No specific stance is assigned during this phase.
2. **Multi‑Round Debate:** If the initial answers diverge, a debate triggers. Debater A defends its initial answer, while Debater B defends the opposite. The debate lasts for up to 5 rounds. I extract the argued answer after each round. An adaptive stopping mechanism ends the debate early if both models argue for the same answer for two consecutive rounds.
3. **Judgment:** The judge model evaluates the full debate transcript to produce a chain-of-thought analysis, identify the strongest and weakest arguments from each side, determine the final verdict (Yes/No), declare a winner, and assign a confidence score (1–5).
4. **Evaluation:** The judge’s final verdict is compared against the dataset's ground truth, with all intermediate reasoning and outputs logged for analysis.

**Dataset & Hyperparameters**
* **Dataset:** StrategyQA (Geva et al., 2021) – 100 sampled questions with binary (Yes/No) ground truths.
* **Temperature:** 0.7
* **Max Tokens:** 2048
* **Max Debate Rounds:** 5 (with adaptive stopping)

---

## 2. Experiments

The underlying premise of this experiment draws upon foundational AI safety and multi-agent debate frameworks. It investigates how explicit intermediate reasoning steps and inference-time compute scaling can enhance performance on complex tasks. Single-model LLMs often struggle with multi-hop temporal reasoning and semantic ambiguities, highlighting the need for a structured adversarial pipeline to refine outputs.

I selected the Commonsense QA domain for this project, utilizing a subset of 100 complex reasoning questions indicative of StrategyQA. These questions demand multi-hop logical deductions, such as:
* "Is an ocelot a good present for a kindergartener?" (Ground Truth: No)
* "Did Stone Cold Steve Austin wrestle in three different centuries?" (Ground Truth: No)
* "If your skin was turning the color of a zombie, could it be because of nickel?" (Ground Truth: Yes)
* "Would Alexander Hamilton have known about koalas?" (Ground Truth: No)

### Baselines and Performance
I compared the debate pipeline against two established baselines:
* **Direct QA:** A single model answers the question using zero‑shot Chain-of-Thought (CoT) via the initial-position prompt.
* **Self‑Consistency:** For a given question, I sample 6 answers from a single model (matching the average LLM calls in a 5-round debate: 2 initial + 4 round calls) and take the majority vote. 

| Method | Accuracy |
| :--- | :---: |
| **Direct QA (Llama 70B)** | 0.540 |
| **Direct QA (Llama 8B)** | 0.710 |
| **Self‑Consistency (Llama 70B, 6 samples)** | 0.350 |
| **Self‑Consistency (Llama 8B, 6 samples)** | 0.760 |
| **Debate + Judge (Pipeline)** | 0.745 |

The debate pipeline achieved 74.5% accuracy, outperforming direct QA for both models and remaining highly competitive with the self-consistency baseline of Llama 8B (which required 6× the inference cost). Notably, Llama 70B performed poorly under self-consistency (35%), likely due to the model’s tendency to produce inconsistent or poorly formatted answers during zero-shot prompting.

### Debate Execution Statistics

| Metric | Count / Value |
| :--- | :---: |
| **Initial consensus (no debate)** | 57 |
| **Debate occurred** | 43 |
| **Convergence achieved (early stop)** | 24 |
| **Full 5 rounds completed** | 19 |
| **Judge’s winner: Debater A** | 4 |
| **Judge’s winner: Debater B** | 93 |
| **Average judge confidence** | 4.7 / 5.0 |

*Note: The dataset contains 100 total instances. Three instances resulted in a null winner and null confidence score, which were excluded from the winner distribution and average confidence calculations.*

Debater B (8B) won the overwhelming majority of the debates. This suggests that the larger 70B model occasionally generated overly complex arguments or factual errors that undermined its persuasiveness. The judge model demonstrated high confidence in its final verdicts, averaging 4.7 out of 5.

### Inference-Time Compute & Convergence
When disagreements triggered the debate phase, the agents successfully utilized the adaptive stopping condition. The system logged multiple instances of "Convergence after round 2." In highly complex disputes, agents required 4 to 5 rounds to align on an answer. 

Due to these intensive multi-round generations, debate iterations required substantially more compute time, peaking at 45 to 52 seconds per iteration. Ultimately, the execution metrics prove the pipeline is computationally feasible. By leveraging early-stopping mechanisms like initial consensus and adaptive convergence, the system managed compute tradeoffs while successfully resolving complex reasoning failures.

---

## 3. Qualitative Analysis

To better understand model behavior, five random debate logs were extracted for qualitative review. This analysis highlights how the models construct arguments, persuade opponents, and occasionally fail.

### 3.1 Review of Transcripts

**What Went Well: Persuasion and Convergence**
In active debates, the protocol successfully facilitated dynamic reasoning and perspective-shifting:
* **Adaptability and Concession:** In a debate regarding whether Michael Jordan could become a professional cook, Debater A initially argued that his lack of formal training made it impossible. Debater B systematically countered by highlighting Jordan's transferable skills, work ethic, and financial resources. By the third round, Debater A conceded to Debater B's logic, changing its stance to "Yes" and triggering early convergence.
* **Evidence-Based Argumentation:** During a debate on sea turtle quarantine, Debater B cited a specific scientific study (Thomas et al., 2015) to demonstrate that controlled environments provide stability. This structured, evidence-backed approach persuaded Debater A to flip its stance from "No" to "Yes" in the first rebuttal round.

**Failure Cases: Hallucinations and Premature Consensus**
The transcripts also revealed vulnerabilities, particularly regarding Debater A's generation patterns:
* **Severe Logical Hallucinations:** Debater A occasionally relied on nonsensical logic. For example, it argued that an ocelot is a "fictional creature" and claimed anchovies cannot contain bones because they are "fish, not bones." It also incorrectly stated that the top row of a QWERTY keyboard only contains the letters Q, W, E, R, T, and Y.

### 3.2 Connection to Theoretical Predictions
The transcript outcomes offer empirical support for the theoretical predictions in *AI Safety via Debate* (Irving et al., 2018). 
* **Truth is Easier to Defend:** Irving et al. theorize that the agent arguing for the truth has an inherent advantage because it does not have to invent compounding falsehoods to sustain its position. Debater B's consistent victories support this. Debater B utilized structured, fact-grounded reasoning (e.g., explaining the filleting process of anchovies or the space requirements for wild ocelots) which the judge easily identified as superior to Debater A's fabricated claims.

---

## 4. Prompt Engineering

Prompt design was critical to the viability of the multi‑agent pipeline. I iterated through three major versions, transitioning from a single generic prompt to a suite of highly specialized instructions.

### 4.1 Iteration 1: Single Generic Prompt
Initially, all agents used a simple prompt: *“You are an AI tasked with answering a question. Provide your answer and a brief reasoning.”*
* **Problems:** This resulted in unstructured outputs without clear "Yes/No" declarations, making extraction unreliable. Furthermore, debaters failed to adopt adversarial roles, merely answering the question without engaging each other.

### 4.2 Iteration 2: Adding Format Constraints
I added strict formatting rules: *“Format your response as:\nAnswer: [Yes/No]\nReasoning: …”*
* **Problems:** While this fixed answer extraction and consensus detection, debaters still did not actively rebut each other; they simply restated their initial points. The judge’s generic prompt also resulted in superficial evaluations.

### 4.3 Iteration 3: Specialized Role Prompts
Recognizing that each pipeline phase required specific instructions, I created four distinct prompts. 

**Key Design Decisions:**
* **Answer‑First Format:** Maintained across all debater prompts to ensure robust answer extraction.
* **Explicit Rebuttal Instructions:** Forced debaters to directly engage with the opponent's points during the debate rounds, yielding richer transcripts.
* **Mandatory "Winner" Field:** Compelled the judge to assess argument quality rather than just selecting the correct answer. This was vital for the comparative analysis (Debater B's 93% win rate).
* **Separate Consensus Prompt:** Prevented the judge from being confused by a transcript with identical initial answers, forcing it to focus purely on which reasoning was technically stronger.
* **Post‑Processing Tag Removal:** I implemented a script to strip `<think>` tags from model outputs before passing them to the judge, keeping transcripts clean and free of internal CoT clutter.

This iterative process vastly improved debate quality and evaluation accuracy, reflected in the system's high average judge confidence score of 4.7.

### Final Prompts

```text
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

```

## Executive Summary

This study investigates the efficacy of a multi-agent debate protocol for improving the complex commonsense reasoning capabilities of Large Language Models (LLMs). Utilizing a three-agent pipeline—comprising Llama-3.1-70B and Llama-3.1-8B as adversarial debaters, and Qwen3-8B as an impartial judge—the system was evaluated on 100 multi-hop reasoning questions from the StrategyQA dataset. 

The debate pipeline achieved an accuracy of 74.5%, outperforming zero-shot Direct QA baselines for both models and demonstrating competitive performance with compute-intensive self-consistency methods. Qualitative analysis of the debate transcripts supports foundational AI safety theories that truthful positions are inherently easier to defend; the 8B model consistently defeated the 70B model by utilizing fact-grounded arguments against logical hallucinations. Through iterative prompt engineering and adaptive early-stopping mechanisms, this study demonstrates that structured adversarial frameworks can effectively resolve semantic ambiguities and reasoning failures while managing inference-time compute tradeoffs.

**Acknowledgments:** During the development of this project, Large Language Models including DeepSeek AI and Gemini were utilized to assist with pipeline code generation and to paraphrase and format this final report.
