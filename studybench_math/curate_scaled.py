#!/usr/bin/env python3
"""Scaled StudyBench curation (Baseline vs Naive Guidance pass@k) targeting >= 100 filtered Transfer samples.

Uses:
  - Target model: gpt-oss-120b (reasoning_effort="low")
  - Judge model: DeepSeek-V4.1-Flash (validated: 100% TNR, 0% FPR, 92.5% Acc on NT/Alg)
  - Naive Guidance: Textbook Theorem DAG + Structured 3-4 step Proof Plan
  - Reachability Certification: pass@k (default k=3, early-stopping on first PASS)
"""

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

from studybench_math.curation import format_dag_guidance
from studybench_math.judge import judge_proof
from studybench_math.llm_client import LLMClient
from studybench_math.schemas import OlympiadProblem, TheoremNode

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def to_olympiad_problem(raw: Dict[str, Any]) -> OlympiadProblem:
    return OlympiadProblem(
        id=raw["id"],
        domain=raw["domain"],
        source=raw["source"],
        statement=raw["statement"],
        reference_proof=raw["reference_proof"],
        dependency_ids=raw["dependency_ids"],
        depth=raw["depth"],
        milestones=raw["milestones"],
    )


def build_scaled_splits(
    annotated: List[Dict[str, Any]],
    n_train: int = 18,
    n_app: int = 24,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Keep existing train/app splits if present; assign all other valid items to transfer_cands."""
    valid = [x for x in annotated if x.get("valid")]
    train_path = DATA_DIR / "train_exercises_scaled.json"
    app_path = DATA_DIR / "application_set_scaled.json"

    if train_path.exists() and app_path.exists():
        train_items = json.loads(train_path.read_text())
        app_items = json.loads(app_path.read_text())
        used_ids = {x["id"] for x in train_items} | {x["id"] for x in app_items}
        transfer_cands = [x for x in valid if x["id"] not in used_ids]
    else:
        numina_easy = [x for x in valid if x["id"].startswith("NUMINA_") and x["depth"] <= 2]
        others = [x for x in valid if x not in numina_easy]

        def pick_balanced(pool: List[Dict[str, Any]], total: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
            picked: List[Dict[str, Any]] = []
            used_ids = set()
            per_dom = total // 3
            for dom in ["Number Theory", "Algebra", "Combinatorics"]:
                dom_items = [x for x in pool if x["domain"] == dom and x["id"] not in used_ids][:per_dom]
                picked.extend(dom_items)
                used_ids.update(x["id"] for x in dom_items)
            for x in pool:
                if len(picked) >= total:
                    break
                if x["id"] not in used_ids:
                    picked.append(x)
                    used_ids.add(x["id"])
            return picked, [x for x in pool if x["id"] not in used_ids]

        train_items, rem1 = pick_balanced(numina_easy, n_train)
        app_items, rem2 = pick_balanced(rem1, n_app)
        transfer_cands = others + rem2

    # Prioritize Depth=2 -> Depth>=3 -> Depth=1, NT/Algebra (highest judge kappa=0.85) -> Comb, shorter clean proofs first
    def sort_key(x: Dict[str, Any]):
        depth_rank = 0 if x["depth"] == 2 else (1 if x["depth"] >= 3 else 2)
        dom_rank = 0 if x["domain"] in ("Number Theory", "Algebra") else 1
        src_rank = 0 if x["id"].startswith("NUMINA_") else 1
        return (depth_rank, dom_rank, src_rank, len(x.get("reference_proof", "")))

    transfer_cands.sort(key=sort_key)
    return train_items, app_items, transfer_cands


def build_proof_plan_guidance(
    client: LLMClient,
    cand: Dict[str, Any],
    prob: OlympiadProblem,
    bank_map: Dict[str, TheoremNode],
    judge_model: str,
) -> Tuple[str, str]:
    """Return (full_guidance_text, proof_plan_text)."""
    plan = cand.get("proof_plan", "").strip()
    if not plan:
        plan_prompt = (
            "Distill a concise 3-4 step Textbook Proof Plan (key substitutions, inequalities/identities, "
            "and case splits) from the reference proof so a student can reconstruct the full rigorous proof.\n\n"
            f"Problem:\n{prob.statement}\n\n"
            f"Reference Proof:\n{prob.reference_proof[:3000]}"
        )
        try:
            plan = client.chat(
                model=judge_model,
                messages=[{"role": "user", "content": plan_prompt}],
                max_tokens=2048,
                temperature=0.0,
            )["content"].strip()
        except Exception:
            plan = cand.get("lemma_guidance", "").strip()
    dag_ctx = format_dag_guidance(prob, bank_map, max_level=2, include_proof=True)
    if plan:
        dag_ctx += "\n\nTextbook Proof Plan:\n" + plan
    return dag_ctx, plan


def eval_candidate_pair(
    client: LLMClient,
    cand: Dict[str, Any],
    bank_map: Dict[str, TheoremNode],
    target_model: str,
    judge_model: str,
    guid_k: int = 3,
) -> Dict[str, Any]:
    prob = to_olympiad_problem(cand)
    sys_msg = "You are an expert olympiad mathematician. Write rigorous, complete proofs."

    # 1. Zero-shot Baseline (k=1, low effort)
    base_sol = client.chat(
        model=target_model,
        messages=[
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": f"Problem:\n{prob.statement}\n\nWrite a complete, rigorous proof."},
        ],
        max_tokens=6144,
        temperature=0.0,
        reasoning_effort="low",
    )
    base_verdict = judge_proof(client, prob, base_sol["content"], judge_model=judge_model, max_tokens=6144)
    base_pass = base_verdict.get("verdict") == "PASS"

    if base_pass:
        print(f"    -> [{prob.id} | {prob.domain} d={prob.depth}] base=PASS | guid=SKIPPED | kept=False", flush=True)
        return {
            "problem": cand,
            "baseline_passed": True,
            "baseline_verdict": base_verdict.get("verdict"),
            "naive_guidance_passed": True,
            "naive_guidance_verdict": "SKIPPED_BASE_PASS",
            "guidance_attempts": 0,
            "kept_in_filtered_transfer": False,
        }

    # 2. Naive Guidance (Theorem DAG + Proof Plan), pass@guid_k with early stopping
    dag_ctx, plan_text = build_proof_plan_guidance(client, cand, prob, bank_map, judge_model)
    cand = {**cand, "proof_plan": plan_text}

    guid_pass = False
    last_verdict = "FAIL"
    attempts_used = 0
    for att in range(guid_k):
        attempts_used = att + 1
        temp = 0.0 if att == 0 else 0.7
        guid_sol = client.chat(
            model=target_model,
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": f"{dag_ctx}\n\nProblem:\n{prob.statement}\n\nWrite a complete, rigorous proof."},
            ],
            max_tokens=6144,
            temperature=temp,
            reasoning_effort="low",
        )
        guid_verdict = judge_proof(client, prob, guid_sol["content"], judge_model=judge_model, max_tokens=6144)
        last_verdict = guid_verdict.get("verdict", "FAIL")
        if last_verdict == "PASS":
            guid_pass = True
            break

    kept = (base_verdict.get("verdict") == "FAIL") and guid_pass
    print(
        f"    -> [{prob.id} | {prob.domain} d={prob.depth}] base={base_verdict.get('verdict')} "
        f"| guid={last_verdict} (att={attempts_used}/{guid_k}) | kept={kept}",
        flush=True,
    )
    return {
        "problem": cand,
        "baseline_passed": base_pass,
        "baseline_verdict": base_verdict.get("verdict"),
        "naive_guidance_passed": guid_pass,
        "naive_guidance_verdict": last_verdict,
        "guidance_attempts": attempts_used,
        "kept_in_filtered_transfer": kept,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--target-transfer", type=int, default=100)
    parser.add_argument("--guid-k", type=int, default=3)
    args = parser.parse_args()

    bank_list = [TheoremNode(**x) for x in json.loads((DATA_DIR / "theorem_bank.json").read_text())]
    bank_map = {n.id: n for n in bank_list}
    annotated = json.loads((DATA_DIR / "annotated_pool.json").read_text())

    train_items, app_items, transfer_cands = build_scaled_splits(annotated, n_train=18, n_app=24)
    (DATA_DIR / "train_exercises_scaled.json").write_text(json.dumps(train_items, indent=2))
    (DATA_DIR / "application_set_scaled.json").write_text(json.dumps(app_items, indent=2))
    print(f"Splits: train={len(train_items)}, app={len(app_items)}, transfer_cands={len(transfer_cands)}", flush=True)

    log_path = DATA_DIR / "curation_log_scaled.json"
    curation_log: Dict[str, Dict[str, Any]] = {}
    if log_path.exists():
        for entry in json.loads(log_path.read_text()):
            curation_log[entry["problem"]["id"]] = entry

    kept_count = sum(1 for v in curation_log.values() if v.get("kept_in_filtered_transfer") and v.get("baseline_verdict") == "FAIL")
    todo = [c for c in transfer_cands if c["id"] not in curation_log]
    print(f"Already curated={len(curation_log)} (kept={kept_count}), remaining_cands={len(todo)}", flush=True)

    client = LLMClient(stream=True, timeout=120)
    target_model = os.environ.get("MODEL_NAME", "gpt-oss-120b")
    judge_model = os.environ.get("JUDGE_MODEL_NAME", "DeepSeek-V4.1-Flash")

    def save_progress() -> Tuple[int, int, int]:
        vals = list(curation_log.values())
        kept_c = sum(1 for v in vals if v.get("kept_in_filtered_transfer") and v.get("baseline_verdict") == "FAIL")
        base_c = sum(1 for v in vals if v.get("baseline_passed"))
        guid_c = sum(1 for v in vals if v.get("naive_guidance_passed"))
        log_path.write_text(json.dumps(vals, indent=2))
        filtered = [v["problem"] for v in vals if v.get("kept_in_filtered_transfer") and v.get("baseline_verdict") == "FAIL"]
        (DATA_DIR / "transfer_set_scaled.json").write_text(json.dumps(filtered, indent=2))
        return kept_c, base_c, guid_c

    chunk_size = args.workers * 2
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for start in range(0, len(todo), chunk_size):
            if kept_count >= args.target_transfer:
                break
            chunk = todo[start : start + chunk_size]
            futures = [
                ex.submit(eval_candidate_pair, client, c, bank_map, target_model, judge_model, args.guid_k)
                for c in chunk
            ]
            for fut in as_completed(futures):
                try:
                    r = fut.result()
                    curation_log[r["problem"]["id"]] = r
                except Exception as e:
                    print(f"    -> [WARN] candidate error skipped: {e}", flush=True)
            kept_count, base_tot, guid_tot = save_progress()
            print(
                f"  Curated={len(curation_log)} | Raw Baseline={base_tot}/{len(curation_log)} "
                f"| Raw NaiveGuidance={guid_tot}/{len(curation_log)} | Kept(Base=0,Guid=1)={kept_count}/{args.target_transfer}",
                flush=True,
            )

    filtered = [v["problem"] for v in curation_log.values() if v.get("kept_in_filtered_transfer")]
    print(
        f"Done! Saved {len(filtered)} filtered Transfer samples "
        f"| domains={Counter(x['domain'] for x in filtered)} "
        f"| depths={Counter(x['depth'] for x in filtered)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
