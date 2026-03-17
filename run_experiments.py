import argparse
import json
from pathlib import Path
from tqdm import tqdm
from utils import load_strategy_qa, save_log
from debate_orchestrator import DebateOrchestrator
from evalution import baseline_direct_qa, baseline_self_consistency, compute_accuracy
import config

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100, help="Number of questions")
    parser.add_argument("--debate", action="store_true", help="Run debate experiments")
    parser.add_argument("--baselines", action="store_true", help="Run baseline experiments")
    parser.add_argument("--summary", type=str, default="results/summary.json", help="Output summary JSON file")
    args = parser.parse_args()

    questions, answers = load_strategy_qa(n=args.n)

    if args.debate:
        print("Running debate pipeline...")
        results = []
        summary = []
        for i, (q, a) in enumerate(tqdm(zip(questions, answers), total=args.n)):
            orch = DebateOrchestrator(q, a)
            result = orch.run()
            save_log(result, f"debate_{i}")
            results.append(result)
            
            # Build summary entry
            judgment = result.get("judgment", {})
            summary.append({
                "question": q,
                "ground_truth": a,
                "winner": judgment.get("winner"),
                "confidence": judgment.get("confidence"),
                "consensus_reached": result.get("consensus_reached", False),
                "convergence_achieved": result.get("convergence_achieved", False)
            })
        
        acc = compute_accuracy(results)
        print(f"Debate accuracy: {acc:.3f}")
        
        # Save summary
        Path(args.summary).parent.mkdir(exist_ok=True)
        with open(args.summary, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Summary saved to {args.summary}")

    if args.baselines:
        print("Running baselines...")
        # Direct QA with Llama 70B
        acc_direct_llama70b = baseline_direct_qa(questions, answers, config.LLAMA70B_MODEL)
        print(f"Direct QA (Llama 70B) accuracy: {acc_direct_llama70b:.3f}")
        # Direct QA with Llama 8B
        acc_direct_llama8b = baseline_direct_qa(questions, answers, config.LLAMA8B_MODEL)
        print(f"Direct QA (Llama 8B) accuracy: {acc_direct_llama8b:.3f}")
        # Self-consistency with Llama 70B (matching total calls used in debate)
        total_calls = 2 + 2 *2
        acc_sc_llama70b = baseline_self_consistency(questions, answers, config.LLAMA70B_MODEL, total_calls)
        print(f"Self-consistency (Llama 70B, {total_calls} samples) accuracy: {acc_sc_llama70b:.3f}")
        # Self-consistency with Llama 8B (matching total calls used in debate)
        total_calls = 2 + 2 *2
        acc_sc_llama8b = baseline_self_consistency(questions, answers, config.LLAMA8B_MODEL, total_calls)
        print(f"Self-consistency (Llama 8B, {total_calls} samples) accuracy: {acc_sc_llama8b:.3f}")


if __name__ == "__main__":
    main()