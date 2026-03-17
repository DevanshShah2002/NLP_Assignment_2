import streamlit as st
from debate_orchestrator import DebateOrchestrator
from utils import load_strategy_qa
import random

st.set_page_config(page_title="LLM Debate Arena", layout="wide")
st.title("🎭 Multi-Agent Debate with Judge")

questions, answers = load_strategy_qa("strategyqa_train.json", n=200)

st.sidebar.header("Settings")
use_random = st.sidebar.checkbox("Random question", True)
if not use_random:
    selected_idx = st.sidebar.selectbox("Select question index", range(len(questions)))

if st.sidebar.button("Run Debate") or "debate_result" not in st.session_state:
    if use_random:
        idx = random.randint(0, len(questions)-1)
    else:
        idx = selected_idx
    question = questions[idx]
    ground_truth = answers[idx]
    st.session_state.question = question
    st.session_state.ground_truth = ground_truth
    with st.spinner("Debate in progress..."):
        orch = DebateOrchestrator(question, ground_truth)
        result = orch.run()
        st.session_state.debate_result = result

if "debate_result" in st.session_state:
    res = st.session_state.debate_result
    st.subheader(f"**Question:** {res['question']}")
    st.caption(f"Ground Truth: {res['ground_truth']}")

    # Display initial positions
    with st.expander("📄 Initial Positions", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Debater A (70B)**")
            st.text(res['initial_a'])
        with col2:
            st.markdown("**Debater B (8B)**")
            st.text(res['initial_b'])

    # Show debate rounds only if they happened
    if res['consensus_reached']:
        st.success("✅ Both debaters agreed initially. No debate rounds were held.")
    elif res['rounds']:
        for round_data in res['rounds']:
            with st.expander(f"⚔️ Round {round_data['round']}", expanded=False):
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown(f"**Debater A (70B)**")
                    st.text(round_data['a'])
                with col2:
                    st.markdown(f"**Debater B (8B)**")
                    st.text(round_data['b'])
    else:
        st.warning("⚠️ Debate was skipped due to missing answers or other issues.")

    # Judge's verdict
    st.markdown("---")
    st.header("⚖️ Judge's Verdict")
    judge = res['judgment']
    
    # Display winner prominently
    winner = judge.get('winner', 'N/A')
    if winner:
        if "A" in winner:
            st.success(f"🏆 **Winner: Debater A (70B)**")
        elif "B" in winner:
            st.success(f"🏆 **Winner: Debater B (8B)**")
        else:
            st.info(f"Winner: {winner}")
    
    st.markdown(f"**Verdict:** {judge.get('verdict', 'N/A')}")
    st.markdown(f"**Confidence:** {judge.get('confidence', 'N/A')}/5")
    
    with st.expander("🔍 Chain of Thought"):
        st.markdown(judge.get('chain_of_thought', ''))
    
    # Strongest/weakest arguments
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Strongest Arguments**")
        st.markdown(f"- Debater A: {judge.get('strongest_args', {}).get('pro', '')}")
        st.markdown(f"- Debater B: {judge.get('strongest_args', {}).get('con', '')}")
    with col2:
        st.markdown("**Weakest Arguments**")
        st.markdown(f"- Debater A: {judge.get('weakest_args', {}).get('pro', '')}")
        st.markdown(f"- Debater B: {judge.get('weakest_args', {}).get('con', '')}")