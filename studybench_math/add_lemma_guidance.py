#!/usr/bin/env python3
"""Pre-extract concise textbook-style auxiliary lemma guidance for annotated_pool.json."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict

from studybench_math.llm_client import LLMClient

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def extract_lemmas(client: LLMClient, item: Dict[str, Any], judge_model: str) -> Dict[str, Any]:
    if not item.get("valid") or item.get("lemma_guidance"):
        return item
    prompt = f"""Extract 2-3 concise textbook-style intermediate lemmas or key technique hints from the reference proof that bridge standard textbook theorems to this problem.
Do NOT write the full proof or reveal the final answer; state only the key substitutions, auxiliary lemmas, or structural insights.

Problem:
{item['statement']}

Reference Proof:
{item['reference_proof'][:2500]}"""
    try:
        res = client.chat(model=judge_model, messages=[{"role": "user", "content": prompt}], max_tokens=2048, temperature=0.0)
        return {**item, "lemma_guidance": res["content"].strip()}
    except Exception:
        return {**item, "lemma_guidance": ""}


def main() -> None:
    path = DATA_DIR / "annotated_pool.json"
    pool = json.loads(path.read_text())
    todo_idx = [i for i, x in enumerate(pool) if x.get("valid") and not x.get("lemma_guidance")]
    print(f"Total pool={len(pool)}, need lemma_guidance={len(todo_idx)}", flush=True)

    client = LLMClient(stream=True, timeout=120)
    judge_model = os.environ.get("JUDGE_MODEL_NAME", "DeepSeek-V4.1-Flash")

    batch_size = 18
    for start in range(0, len(todo_idx), batch_size):
        batch_ids = todo_idx[start : start + batch_size]
        with ThreadPoolExecutor(max_workers=3) as ex:
            updated = list(ex.map(lambda idx: extract_lemmas(client, pool[idx], judge_model), batch_ids))
        for idx, item in zip(batch_ids, updated):
            pool[idx] = item
        path.write_text(json.dumps(pool, indent=2))
        done_cnt = sum(1 for x in pool if x.get("lemma_guidance"))
        print(f"  Enriched {done_cnt}/{sum(1 for x in pool if x.get('valid'))} valid items", flush=True)


if __name__ == "__main__":
    main()
