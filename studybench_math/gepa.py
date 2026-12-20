"""GEPA (Genetic-Pareto Reflective Prompt Evolution) for StudyBench-MathProof.

Evolves a system prompt using natural-language reflection over failure traces
on the closed-world textbook training exercises, maintaining a Pareto frontier
across mathematical domains (Number Theory, Algebra, Combinatorics).
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

from studybench_math.judge import judge_proof
from studybench_math.llm_client import LLMClient
from studybench_math.schemas import OlympiadProblem, TheoremNode


def format_theorem_catalog(bank: List[TheoremNode]) -> str:
    lines = []
    for n in bank:
        lines.append(f"- [{n.id} | L{n.level} | {n.domain}] {n.title}: {n.statement}")
    return "\n".join(lines)


def evaluate_prompt_on_train(
    client: LLMClient,
    prompt_text: str,
    train_items: List[OlympiadProblem],
    target_model: str,
    judge_model: str,
    workers: int = 3,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """Evaluate a candidate prompt on training exercises with bounded concurrency."""
    domain_hits: Dict[str, List[float]] = {}

    def _run_one(prob: OlympiadProblem) -> Dict[str, Any]:
        sol = client.chat(
            model=target_model,
            messages=[
                {"role": "system", "content": prompt_text},
                {"role": "user", "content": f"Problem:\n{prob.statement}\n\nWrite a complete, rigorous proof."},
            ],
            max_tokens=8192,
            temperature=0.0,
        )
        verdict = judge_proof(client, prob, sol["content"], judge_model=judge_model, max_tokens=6144)
        passed = verdict.get("verdict") == "PASS"
        print(f"    [GEPA] {prob.id} -> {verdict.get('verdict')} ({sol['elapsed_s']}s)", flush=True)
        return {
            "problem_id": prob.id,
            "domain": prob.domain,
            "passed": passed,
            "fatal_flaws": verdict.get("fatal_flaws", []),
            "milestone_passed": verdict.get("milestone_passed", []),
            "summary": verdict.get("summary", ""),
            "proof_excerpt": sol["content"][:800],
        }

    with ThreadPoolExecutor(max_workers=workers) as ex:
        traces = list(ex.map(_run_one, train_items))

    for t in traces:
        domain_hits.setdefault(t["domain"], []).append(1.0 if t["passed"] else 0.0)

    scores = {d: sum(v) / len(v) for d, v in domain_hits.items()}
    scores["overall"] = sum(1.0 if t["passed"] else 0.0 for t in traces) / len(traces)
    return scores, traces


def reflect_and_mutate_prompt(
    client: LLMClient,
    parent_prompt: str,
    traces: List[Dict[str, Any]],
    theorem_catalog: str,
    model: str,
) -> str:
    """Use reflective LLM feedback on failed/partial traces to evolve the prompt."""
    failures = [t for t in traces if not t["passed"]]
    feedback_lines = []
    for t in (failures or traces[:2]):
        feedback_lines.append(
            f"- {t['problem_id']} ({t['domain']}): passed={t['passed']}, "
            f"flaws={t['fatal_flaws']}, summary={t['summary']}"
        )
    feedback_str = "\n".join(feedback_lines)

    meta_prompt = f"""You are optimizing a system prompt for an Olympiad math theorem-proving agent (Algebra, Number Theory, Combinatorics).

Current System Prompt:
\"\"\"{parent_prompt}\"\"\"

Textbook Theorem Catalog (closed-world knowledge base):
{theorem_catalog}

Training Execution Feedback:
{feedback_str}

Task:
Diagnose why the agent failed (or where its proof strategy is weak) and write an IMPROVED, concise, actionable system prompt (under 350 words) that:
1. Guides the agent on how to recognize and chain textbook theorems (e.g., LTE, Multiplicative Order, Titu's Lemma, AM-GM, Pigeonhole, Invariants).
2. Enforces rigorous edge-case checks (e.g., p=2 vs odd prime, minimal prime factor, 0 mod n in PHP, xyz=1 normalization).
3. Keeps scratchpad reasoning focused so the final proof is complete and well-structured.

Output ONLY the new system prompt text, with no extra commentary."""

    res = client.chat(
        model=model,
        messages=[{"role": "user", "content": meta_prompt}],
        max_tokens=4096,
        temperature=0.7,
    )
    evolved = res["content"].strip()
    return evolved if len(evolved) > 40 else parent_prompt


def is_pareto_dominated(cand_scores: Dict[str, float], other_scores: Dict[str, float], dims: List[str]) -> bool:
    ge_all = all(other_scores.get(d, 0.0) >= cand_scores.get(d, 0.0) for d in dims)
    gt_one = any(other_scores.get(d, 0.0) > cand_scores.get(d, 0.0) for d in dims)
    return ge_all and gt_one


def run_gepa(
    client: LLMClient,
    bank: List[TheoremNode],
    train_items: List[OlympiadProblem],
    target_model: str,
    judge_model: str,
    generations: int = 2,
    children_per_gen: int = 2,
    workers: int = 3,
    out_path: Path = None,
) -> Dict[str, Any]:
    """Run GEPA reflective prompt evolution and return evolved artifacts."""
    catalog = format_theorem_catalog(bank)
    seed_prompt = (
        "You are an expert olympiad mathematician specializing in Number Theory, Algebra, and Combinatorics. "
        "Before writing your proof, identify which foundational theorems apply, check all boundary conditions "
        "(e.g., parity, gcd, division by zero, equality cases), and write a complete, rigorous proof."
    )

    dims = sorted({p.domain for p in train_items})
    population: List[Dict[str, Any]] = []

    print("[GEPA] Evaluating Generation 0 (seed prompt)...", flush=True)
    s0, tr0 = evaluate_prompt_on_train(client, seed_prompt, train_items, target_model, judge_model, workers=workers)
    population.append({"gen": 0, "prompt": seed_prompt, "scores": s0, "traces": tr0})
    print(f"  -> Gen 0 overall={s0['overall']:.2f} | {s0}", flush=True)

    for gen in range(1, generations + 1):
        # Compute Pareto frontier from current population
        frontier = [
            p for i, p in enumerate(population)
            if not any(is_pareto_dominated(p["scores"], q["scores"], dims) for j, q in enumerate(population) if i != j)
        ]
        for child_idx in range(children_per_gen):
            parent = frontier[child_idx % len(frontier)]
            print(f"[GEPA] Gen {gen} child {child_idx+1}: mutating from parent (overall={parent['scores']['overall']:.2f})...", flush=True)
            child_prompt = reflect_and_mutate_prompt(client, parent["prompt"], parent["traces"], catalog, target_model)
            sc, tr = evaluate_prompt_on_train(client, child_prompt, train_items, target_model, judge_model, workers=workers)
            population.append({"gen": gen, "prompt": child_prompt, "scores": sc, "traces": tr})
            print(f"  -> Gen {gen} child {child_idx+1} overall={sc['overall']:.2f} | {sc}", flush=True)

    best = max(population, key=lambda x: (x["scores"]["overall"], len(x["prompt"])))
    artifact = {
        "method": "GEPA",
        "best_prompt": best["prompt"],
        "best_train_scores": best["scores"],
        "history": [
            {"gen": p["gen"], "scores": p["scores"], "prompt": p["prompt"]}
            for p in population
        ],
    }
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(artifact, indent=2))
    return artifact
