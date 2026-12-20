#!/usr/bin/env python3
"""Scaled reliability & calibration test for the DeepSeek-V4.1-Flash judge.

Evaluates 60 diverse problems (20 Number Theory, 20 Algebra, 20 Combinatorics)
totaling 120 proofs (60 valid reference proofs + 60 planted-flaw proofs).
Supports incremental checkpointing & resume.
"""

import argparse
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

from studybench_math.judge import extract_json_object, judge_proof
from studybench_math.llm_client import LLMClient
from studybench_math.schemas import OlympiadProblem

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def select_diverse_items(pool: List[Dict[str, Any]], per_domain: int = 20) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = []
    for dom in ["Number Theory", "Algebra", "Combinatorics"]:
        cands = [
            x for x in pool
            if x.get("valid") and x.get("domain") == dom and len(x.get("reference_proof", "")) >= 200
        ]
        # Target ~65% depth=2, ~35% depth>=3
        n_d3 = max(1, per_domain // 3)
        n_d2 = per_domain - n_d3
        d2 = [x for x in cands if x["depth"] == 2][:n_d2]
        d3 = [x for x in cands if x["depth"] >= 3][:n_d3]
        picked = d2 + d3
        for x in cands:
            if len(picked) >= per_domain:
                break
            if x not in picked:
                picked.append(x)
        selected.extend(picked[:per_domain])
    return selected


def inject_subtle_flaw(client: LLMClient, item: Dict[str, Any], model: str) -> Dict[str, str]:
    prompt = f"""Take this valid Olympiad math proof and introduce ONE clear, fatal mathematical flaw that makes the proof INVALID (for example: reverse a key inequality sign, drop a critical case like p=2 or n=0, divide by an expression that can be zero, or replace a key term with a false identity so the algebra no longer holds).
Verify that your modified proof is genuinely mathematically WRONG.

Problem:
{item['statement']}

Valid Reference Proof:
{item['reference_proof'][:2500]}

Output ONLY a valid JSON object with keys:
- "planted_flaw": 1 sentence describing the exact fatal error you introduced
- "flawed_proof": the full modified (invalid) proof text"""
    try:
        res = client.chat(model=model, messages=[{"role": "user", "content": prompt}], max_tokens=4096, temperature=0.3)
        obj = extract_json_object(res["content"])
        fp = obj.get("flawed_proof", "").strip()
        if len(fp) >= 80:
            return {"id": item["id"], "planted_flaw": obj.get("planted_flaw", ""), "flawed_proof": fp}
    except Exception:
        pass
    half = item["reference_proof"][: max(120, len(item["reference_proof"]) // 3)]
    return {"id": item["id"], "planted_flaw": "Truncated proof before establishing main lemma/conclusion.", "flawed_proof": half}


def compute_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    tp = sum(1 for r in records if r["ref_verdict"] == "PASS")
    fn = sum(1 for r in records if r["ref_verdict"] != "PASS")
    tn = sum(1 for r in records if r["flawed_verdict"] == "FAIL")
    fp = sum(1 for r in records if r["flawed_verdict"] == "PASS")
    pe = sum(1 for r in records if r["ref_verdict"] == "PARSE_ERROR" or r["flawed_verdict"] == "PARSE_ERROR")
    total_evals = 2 * n
    po = (tp + tn) / total_evals if total_evals else 0.0
    p_yes_true = 0.5
    p_yes_pred = (tp + fp) / total_evals if total_evals else 0.5
    pe_chance = p_yes_true * p_yes_pred + (1 - p_yes_true) * (1 - p_yes_pred)
    kappa = (po - pe_chance) / (1 - pe_chance) if (1 - pe_chance) > 0 else 0.0
    return {
        "n_pairs": n,
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "tpr": round(tp / n, 4) if n else 0.0,
        "tnr": round(tn / n, 4) if n else 0.0,
        "fpr": round(fp / n, 4) if n else 0.0,
        "accuracy": round(po, 4),
        "cohens_kappa": round(kappa, 4),
        "parse_errors": pe,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-domain", type=int, default=20)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"judge_reliability_{args.per_domain * 3}.json"

    pool = json.loads((DATA_DIR / "annotated_pool.json").read_text())
    items = select_diverse_items(pool, per_domain=args.per_domain)
    print(f"Selected {len(items)} problems ({args.per_domain}/domain).", flush=True)

    existing: Dict[str, Dict[str, Any]] = {}
    if out_path.exists():
        data = json.loads(out_path.read_text())
        for r in data.get("records", []):
            existing[r["problem_id"]] = r

    todo = [it for it in items if it["id"] not in existing]
    print(f"Already evaluated={len(existing)}, remaining={len(todo)}", flush=True)

    client = LLMClient(stream=True, timeout=180)
    judge_model = os.environ.get("JUDGE_MODEL_NAME", "DeepSeek-V4.1-Flash")
    flaw_gen_model = "GLM-5.3"

    def process_one(item: Dict[str, Any]) -> Dict[str, Any]:
        flawed_info = inject_subtle_flaw(client, item, flaw_gen_model)
        prob = OlympiadProblem(
            id=item["id"],
            domain=item["domain"],
            source=item["source"],
            statement=item["statement"],
            reference_proof=item["reference_proof"],
            dependency_ids=item["dependency_ids"],
            depth=item["depth"],
            milestones=item["milestones"],
        )
        v_true = judge_proof(client, prob, item["reference_proof"], judge_model=judge_model, max_tokens=16384)
        v_flawed = judge_proof(client, prob, flawed_info["flawed_proof"], judge_model=judge_model, max_tokens=16384)
        print(
            f"  [{prob.id} | {prob.domain} d={prob.depth}] "
            f"ref={v_true.get('verdict')} | flawed={v_flawed.get('verdict')} "
            f"(flaws={len(v_flawed.get('fatal_flaws', []))})",
            flush=True,
        )
        return {
            "problem_id": prob.id,
            "domain": prob.domain,
            "depth": prob.depth,
            "planted_flaw": flawed_info["planted_flaw"],
            "ref_verdict": v_true.get("verdict"),
            "ref_milestones": v_true.get("milestone_passed"),
            "ref_flaws": v_true.get("fatal_flaws"),
            "flawed_verdict": v_flawed.get("verdict"),
            "flawed_milestones": v_flawed.get("milestone_passed"),
            "flawed_detected": v_flawed.get("fatal_flaws"),
        }

    batch_size = 6
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            res = list(ex.map(process_one, batch))
        for r in res:
            existing[r["problem_id"]] = r
        recs = list(existing.values())
        overall = compute_metrics(recs)
        out_path.write_text(json.dumps({"summary": overall, "records": recs}, indent=2))
        print(
            f"  Checkpoint {len(recs)}/{len(items)} | TPR={overall['tpr']*100:.1f}% | "
            f"TNR={overall['tnr']*100:.1f}% | Acc={overall['accuracy']*100:.1f}% | kappa={overall['cohens_kappa']:.3f}",
            flush=True,
        )

    recs = list(existing.values())
    overall = compute_metrics(recs)
    by_domain: Dict[str, Any] = {}
    for dom in ["Number Theory", "Algebra", "Combinatorics"]:
        by_domain[dom] = compute_metrics([r for r in recs if r["domain"] == dom])
    by_depth: Dict[str, Any] = {}
    for d in sorted({r["depth"] for r in recs}):
        by_depth[str(d)] = compute_metrics([r for r in recs if r["depth"] == d])

    final_obj = {"summary": overall, "by_domain": by_domain, "by_depth": by_depth, "records": recs}
    out_path.write_text(json.dumps(final_obj, indent=2))

    print("\n=== Final 60-Question Judge Reliability Summary ===")
    print(json.dumps({"overall": overall, "by_domain": by_domain, "by_depth": by_depth}, indent=2))


if __name__ == "__main__":
    main()
