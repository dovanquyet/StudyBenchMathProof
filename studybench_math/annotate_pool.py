#!/usr/bin/env python3
"""Annotate raw_olympiad_pool.json with Theorem DAG dependencies, depth, and atomic milestones."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

from studybench_math.judge import extract_json_object
from studybench_math.llm_client import LLMClient

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def format_bank_compact(bank: List[Dict[str, Any]]) -> str:
    return "\n".join(f"- {n['id']} (L{n['level']}, {n['domain']}): {n['title']}" for n in bank)


def annotate_one(
    client: LLMClient,
    item: Dict[str, Any],
    bank_compact: str,
    valid_ids: set,
    judge_model: str,
) -> Dict[str, Any]:
    prompt = f"""Analyze this Olympiad math problem and its reference proof.

Theorem Bank IDs:
{bank_compact}

Problem ({item['domain']}):
{item['statement']}

Reference Proof (excerpt):
{item['reference_proof'][:3000]}

Task:
1. Select 1 to 4 Theorem Bank IDs from the list above that are most relevant to proving this problem.
2. Estimate the compositional dependency depth (1 = direct single theorem, 2 = combines 2 theorems/techniques, 3 = multi-hop 3+ theorems/creative lemma, 4 = deep 4+ hop composition).
3. Extract 3 to 4 concise atomic logical milestones from the reference proof for strict grading.
4. Set "valid_non_geom_proof" to false ONLY if it is actually a geometry problem or missing key problem data.

Output ONLY valid JSON (escape any backslashes as \\\\ or use plain text):
{{
  "dependency_ids": ["ID1", "ID2"],
  "depth": 2,
  "milestones": ["M1", "M2", "M3"],
  "valid_non_geom_proof": true
}}"""

    try:
        res = client.chat(model=judge_model, messages=[{"role": "user", "content": prompt}], max_tokens=4096, temperature=0.0)
        parsed = extract_json_object(res["content"])
        deps = [d for d in parsed.get("dependency_ids", []) if d in valid_ids]
        depth = int(parsed.get("depth", 2))
        milestones = [str(m) for m in parsed.get("milestones", []) if str(m).strip()]
        valid = bool(parsed.get("valid_non_geom_proof", True)) and len(milestones) >= 2 and len(deps) >= 1
        return {
            **item,
            "dependency_ids": deps,
            "depth": max(1, min(4, depth)),
            "milestones": milestones[:5],
            "valid": valid,
        }
    except Exception as e:
        return {**item, "dependency_ids": [], "depth": 2, "milestones": [], "valid": False, "error": str(e)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int, default=321)
    args = parser.parse_args()

    bank = json.loads((DATA_DIR / "theorem_bank.json").read_text())
    bank_compact = format_bank_compact(bank)
    valid_ids = {n["id"] for n in bank}
    pool = json.loads((DATA_DIR / "raw_olympiad_pool.json").read_text())[: args.limit]

    out_path = DATA_DIR / "annotated_pool.json"
    existing: Dict[str, Dict[str, Any]] = {}
    if out_path.exists():
        for x in json.loads(out_path.read_text()):
            existing[x["id"]] = x

    todo = [x for x in pool if x["id"] not in existing]
    print(f"Total pool={len(pool)}, already_annotated={len(existing)}, todo={len(todo)}", flush=True)

    client = LLMClient(stream=True)
    judge_model = os.environ.get("JUDGE_MODEL_NAME", "DeepSeek-V4.1-Flash")

    batch_size = 15
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(lambda it: annotate_one(client, it, bank_compact, valid_ids, judge_model), batch))
        for r in results:
            existing[r["id"]] = r
        out_path.write_text(json.dumps(list(existing.values()), indent=2))
        valid_cnt = sum(1 for v in existing.values() if v.get("valid"))
        print(f"  Annotated {len(existing)}/{len(pool)} (valid={valid_cnt})", flush=True)

    all_valid = [v for v in existing.values() if v.get("valid")]
    print(f"Done! Total valid annotated problems: {len(all_valid)}")


if __name__ == "__main__":
    main()
