#!/usr/bin/env python3
"""End-to-end StudyBench-MathProof experiment runner (sequential streaming, 1 concurrent request)."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

from studybench_math.curation import format_dag_guidance
from studybench_math.evoskills import format_skills_for_problem, run_evoskills
from studybench_math.gepa import run_gepa
from studybench_math.judge import judge_proof
from studybench_math.llm_client import LLMClient
from studybench_math.schemas import OlympiadProblem, TheoremNode

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def load_data():
    bank_list = [TheoremNode(**x) for x in json.loads((DATA_DIR / "theorem_bank.json").read_text())]
    bank_map = {n.id: n for n in bank_list}
    train = [OlympiadProblem(**x) for x in json.loads((DATA_DIR / "train_exercises.json").read_text())]
    app = [OlympiadProblem(**x) for x in json.loads((DATA_DIR / "application_set.json").read_text())]
    trans = [OlympiadProblem(**x) for x in json.loads((DATA_DIR / "transfer_set.json").read_text())]
    return bank_list, bank_map, train, app, trans


def eval_method_on_split(
    client: LLMClient,
    method_name: str,
    split_name: str,
    items: List[OlympiadProblem],
    bank_map: Dict[str, TheoremNode],
    target_model: str,
    judge_model: str,
    gepa_prompt: str = "",
    evoskills_list: List[Dict[str, Any]] = None,
    workers: int = 3,
) -> List[Dict[str, Any]]:
    def _eval_one(prob: OlympiadProblem) -> Dict[str, Any]:
        sys_msg = "You are an expert olympiad mathematician. Write rigorous, complete proofs."
        user_msg = f"Problem:\n{prob.statement}\n\nWrite a complete, rigorous proof."

        if method_name == "GEPA":
            sys_msg = gepa_prompt
        elif method_name == "EvoSkills":
            skill_ctx = format_skills_for_problem(evoskills_list or [], prob.domain)
            user_msg = f"{skill_ctx}\n\nProblem:\n{prob.statement}\n\nWrite a complete, rigorous proof."
        elif method_name == "Oracle_Guidance":
            dag_ctx = format_dag_guidance(prob, bank_map, max_level=2)
            user_msg = f"{dag_ctx}\n\nProblem:\n{prob.statement}\n\nWrite a complete, rigorous proof."

        print(f"  [{method_name} | {split_name} | {prob.id} (d={prob.depth})] Solving...", flush=True)
        sol = client.chat(
            model=target_model,
            messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
            max_tokens=8192,
            temperature=0.0,
        )
        verdict = judge_proof(client, prob, sol["content"], judge_model=judge_model, max_tokens=6144)
        passed = verdict.get("verdict") == "PASS"
        print(f"    -> [{prob.id}] {verdict.get('verdict')} ({sol['elapsed_s']}s, milestones={verdict.get('milestone_passed')})", flush=True)
        return {
            "method": method_name,
            "split": split_name,
            "problem_id": prob.id,
            "domain": prob.domain,
            "depth": prob.depth,
            "passed": passed,
            "verdict": verdict.get("verdict"),
            "milestone_passed": verdict.get("milestone_passed", []),
            "fatal_flaws": verdict.get("fatal_flaws", []),
            "solve_elapsed_s": sol["elapsed_s"],
            "proof_chars": len(sol["content"]),
            "proof": sol["content"],
        }

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_eval_one, items))


def build_summary_markdown(all_records: List[Dict[str, Any]]) -> str:
    methods = ["Baseline", "GEPA", "EvoSkills", "Oracle_Guidance"]

    def rate(recs):
        return (sum(1 for r in recs if r["passed"]) / len(recs) * 100.0) if recs else 0.0

    oracle_app = rate([r for r in all_records if r["method"] == "Oracle_Guidance" and r["split"] == "Application"])
    oracle_trans = rate([r for r in all_records if r["method"] == "Oracle_Guidance" and r["split"] == "Transfer"])

    lines = [
        "# StudyBench-MathProof Experiment Results",
        "",
        "## 1. Main Results: Application vs. Transfer & Guidance Gap",
        "",
        "| Method | Application Set (%) | Transfer Set (%) | Transfer Depth=2 (%) | Transfer Depth=3 (%) | Transfer Guidance Gap (pp) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in methods:
        app_r = [r for r in all_records if r["method"] == m and r["split"] == "Application"]
        tr_r = [r for r in all_records if r["method"] == m and r["split"] == "Transfer"]
        d2_r = [r for r in tr_r if r["depth"] == 2]
        d3_r = [r for r in tr_r if r["depth"] == 3]
        app_acc = rate(app_r)
        tr_acc = rate(tr_r)
        d2_acc = rate(d2_r)
        d3_acc = rate(d3_r)
        gap = oracle_trans - tr_acc
        lines.append(f"| {m} | {app_acc:.1f}% | {tr_acc:.1f}% | {d2_acc:.1f}% | {d3_acc:.1f}% | {gap:+.1f} |")

    lines.extend([
        "",
        "## 2. Domain Breakdown (Application + Transfer Combined)",
        "",
        "| Method | Number Theory (%) | Algebra (%) | Combinatorics (%) |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for m in methods:
        nt = rate([r for r in all_records if r["method"] == m and r["domain"] == "Number Theory"])
        alg = rate([r for r in all_records if r["method"] == m and r["domain"] == "Algebra"])
        comb = rate([r for r in all_records if r["method"] == m and r["domain"] == "Combinatorics"])
        lines.append(f"| {m} | {nt:.1f}% | {alg:.1f}% | {comb:.1f}% |")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-evolve", action="store_true", help="Reuse existing GEPA/EvoSkills artifacts")
    parser.add_argument("--workers", type=int, default=3, help="Max concurrent streaming requests")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    target_model = os.environ.get("MODEL_NAME", "gpt-oss-120b")
    judge_model = os.environ.get("JUDGE_MODEL_NAME", "DeepSeek-V4.1-Flash")
    client = LLMClient(stream=True)

    bank_list, bank_map, train, app, trans = load_data()
    gepa_path = RESULTS_DIR / "gepa_artifacts.json"
    evo_path = RESULTS_DIR / "evoskills_library.json"

    if args.skip_evolve and gepa_path.exists():
        gepa_art = json.loads(gepa_path.read_text())
    else:
        gepa_art = run_gepa(client, bank_list, train, target_model, judge_model, generations=2, children_per_gen=2, workers=args.workers, out_path=gepa_path)

    if args.skip_evolve and evo_path.exists():
        evo_art = json.loads(evo_path.read_text())
    else:
        evo_art = run_evoskills(client, bank_list, train, target_model, judge_model, rounds=2, workers=args.workers, out_path=evo_path)

    all_records: List[Dict[str, Any]] = []
    for method in ["Baseline", "GEPA", "EvoSkills", "Oracle_Guidance"]:
        print(f"\n=== Evaluating {method} ===", flush=True)
        all_records.extend(
            eval_method_on_split(
                client, method, "Application", app, bank_map, target_model, judge_model,
                gepa_prompt=gepa_art["best_prompt"], evoskills_list=evo_art["skills"], workers=args.workers,
            )
        )
        all_records.extend(
            eval_method_on_split(
                client, method, "Transfer", trans, bank_map, target_model, judge_model,
                gepa_prompt=gepa_art["best_prompt"], evoskills_list=evo_art["skills"], workers=args.workers,
            )
        )

    (RESULTS_DIR / "eval_results.json").write_text(json.dumps(all_records, indent=2))
    md = build_summary_markdown(all_records)
    (RESULTS_DIR / "summary_table.md").write_text(md)
    print("\n" + md)


if __name__ == "__main__":
    main()
