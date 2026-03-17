# NLP_Assignment_2
# LLM Debate with Judge Pipeline



This repository implements a multi-agent debate system where two LLMs argue for and against a question, and a third LLM judge delivers a verdict. Built for the LLM & Agentic Systems graduate course.



## Setup



1. Clone the repo.

2. Install dependencies: `pip install -r requirements.txt`

3. Copy `.env.example` to `.env` and fill in your API key and model names.

4. Place `strategyqa_train.json` in the root directory (or adjust path in code).



## Usage



- **Streamlit UI**: `streamlit run app.py`

- **Run experiments**: `python run_experiments.py --debate --baselines --n 100`

