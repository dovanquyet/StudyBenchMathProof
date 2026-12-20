"""StudyBench-MathProof curation pipeline: Capability Gap + Reachability + Depth Metrics."""

import argparse
import os
from collections import defaultdict
from typing import Dict, List

from studybench_math.judge import judge_proof
from studybench_math.llm_client import LLMClient
from studybench_math.schemas import CurationResult, OlympiadProblem, TheoremNode


def format_dag_guidance(problem: OlympiadProblem, theorem_bank: Dict[str, TheoremNode], max_level: int = 2, include_proof: bool = True) -> str:
    """Format the problem's prerequisite theorem DAG into in-context textbook guidance."""
    visited: List[str] = []

    def dfs(tid: str) -> None:
        if tid in visited or tid not in theorem_bank:
            return
        node = theorem_bank[tid]
        for pre in node.prerequisites:
            dfs(pre)
        if node.level <= max_level:
            visited.append(tid)

    for dep_id in problem.dependency_ids:
        dfs(dep_id)

    lines = ["Use the following textbook theorems and proofs as guidance:"]
    for tid in visited:
        n = theorem_bank[tid]
        entry = f"- [Level {n.level}: {n.title}] {n.statement}"
        if include_proof and n.proof:
            entry += f" (Proof idea: {n.proof})"
        lines.append(entry)
    return "\n".join(lines)


def evaluate_pass_at_k(
    client: LLMClient,
    problem: OlympiadProblem,
    guidance: str = "",
    k: int = 8,
    target_model: str = "",
    judge_model: str = "",
) -> float:
    """Run k attempts (temperature=0.7 for k>1) and return 1.0 if any passes, else 0.0 (pass@k)."""
    model = target_model or os.environ.get("MODEL_NAME", "gpt-oss-120b")
    temp = 0.0 if k == 1 else 0.7
    prompt = f"{guidance}\n\nProblem:\n{problem.statement}\n\nWrite a complete, rigorous proof." if guidance else f"Problem:\n{problem.statement}\n\nWrite a complete, rigorous proof."

    passes = 0
    for _ in range(k):
        sol = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": "You are an expert olympiad mathematician. Write rigorous, complete proofs."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=16384,
            temperature=temp,
        )
        verdict = judge_proof(client, problem, sol["content"], judge_model=judge_model)
        if verdict.get("verdict") == "PASS":
            passes += 1
    return passes / k


def curate_problem(
    client: LLMClient,
    problem: OlympiadProblem,
    theorem_bank: Dict[str, TheoremNode],
    k: int = 8,
    max_baseline_pass: float = 0.25,
    min_oracle_pass: float = 0.75,
) -> CurationResult:
    """Apply StudyBench's Capability Gap Filter and Reachability Certification."""
    base_rate = evaluate_pass_at_k(client, problem, guidance="", k=k)
    if base_rate > max_baseline_pass:
        return CurationResult(
            problem_id=problem.id,
            depth=problem.depth,
            baseline_pass_at_k=base_rate,
            oracle_guided_pass_at_k=0.0,
            retained=False,
            reason=f"Too easy at baseline ({base_rate:.2f} > {max_baseline_pass:.2f})",
        )

    guidance = format_dag_guidance(problem, theorem_bank, max_level=2)
    oracle_rate = evaluate_pass_at_k(client, problem, guidance=guidance, k=k)
    retained = oracle_rate >= min_oracle_pass
    reason = "Retained (certified reachable)" if retained else f"Not reliably reachable under guidance ({oracle_rate:.2f} < {min_oracle_pass:.2f})"
    return CurationResult(
        problem_id=problem.id,
        depth=problem.depth,
        baseline_pass_at_k=base_rate,
        oracle_guided_pass_at_k=oracle_rate,
        retained=retained,
        reason=reason,
    )


def summarize_by_depth(results: List[CurationResult]) -> Dict[int, Dict[str, float]]:
    """Compute depth-stratified Guidance Gap = oracle_pass - baseline_pass."""
    buckets: Dict[int, List[CurationResult]] = defaultdict(list)
    for r in results:
        buckets[r.depth].append(r)
    summary: Dict[int, Dict[str, float]] = {}
    for depth, items in sorted(buckets.items()):
        n = len(items)
        avg_base = sum(x.baseline_pass_at_k for x in items) / n
        avg_oracle = sum(x.oracle_guided_pass_at_k for x in items) / n
        summary[depth] = {
            "count": n,
            "avg_baseline": round(avg_base, 3),
            "avg_oracle_guided": round(avg_oracle, 3),
            "guidance_gap": round(avg_oracle - avg_base, 3),
        }
    return summary


def run_dry_run() -> None:
    """Validate schemas, DAG formatting, and depth summarization offline."""
    bank = {
        "L0_DIV": TheoremNode("L0_DIV", 0, "Number Theory", "Divisibility", "a | b iff b = ak", "Definition."),
        "L1_FLT": TheoremNode("L1_FLT", 1, "Number Theory", "Fermat's Little Theorem", "a^(p-1) ≡ 1 (mod p)", "...", ["L0_DIV"]),
        "L2_MINP": TheoremNode("L2_MINP", 2, "Number Theory", "Smallest Prime Trick", "If p is min prime | n, gcd(n, p-1)=1", "...", ["L1_FLT"]),
    }
    prob = OlympiadProblem(
        id="NT-DRY-1",
        domain="Number Theory",
        source="Pilot",
        statement="Prove n does not divide 2^n - 1 for n >= 2.",
        reference_proof="...",
        dependency_ids=["L2_MINP"],
        depth=2,
        milestones=["Step 1", "Step 2"],
    )
    guidance = format_dag_guidance(prob, bank)
    assert "[Level 0: Divisibility]" in guidance
    assert "[Level 1: Fermat's Little Theorem]" in guidance
    assert "[Level 2: Smallest Prime Trick]" in guidance
    summary = summarize_by_depth([CurationResult("NT-DRY-1", 2, 0.0, 1.0, True, "Retained")])
    assert summary[2]["guidance_gap"] == 1.0
    print("Dry-run validation passed! Generated guidance:\n" + guidance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Run offline schema and DAG validation")
    args = parser.parse_args()
    if args.dry_run:
        run_dry_run()
