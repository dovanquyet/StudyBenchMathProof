#!/usr/bin/env python3
"""Expand data/raw_olympiad_pool.json with more non-geometry NuminaMath-CoT proof problems."""

import json
import re
from collections import Counter
from pathlib import Path

from studybench_math.ingest_olympiad import fetch_hf_rows, infer_domain, is_clean_non_geom_proof

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main(target_total: int = 650) -> None:
    pool_path = DATA_DIR / "raw_olympiad_pool.json"
    pool = json.loads(pool_path.read_text())
    seen_ids = {x["id"] for x in pool}
    seen_prefixes = {re.sub(r"\s+", " ", x["statement"].strip().lower())[:100] for x in pool}

    print(f"Starting pool size: {len(pool)} (target={target_total})", flush=True)
    added = 0
    for offset in range(4000, 24000, 100):
        if len(pool) >= target_total:
            break
        try:
            rows = fetch_hf_rows("project-numina%2FNuminaMath-CoT", "train", offset, 100)
        except Exception as e:
            print(f"  Skipping offset={offset}: {e}", flush=True)
            continue
        for idx, row in enumerate(rows):
            if len(pool) >= target_total:
                break
            src = (row.get("source") or "").lower()
            if src not in ("olympiads", "aops_forum"):
                continue
            stmt, sol = row.get("problem", ""), row.get("solution", "")
            # Prefer shorter/cleaner proof problems (higher Depth=2 reachability yield!)
            if not is_clean_non_geom_proof(stmt, sol):
                continue
            if len(sol) > 3500:
                continue
            item_id = f"NUMINA_{offset + idx}"
            key = re.sub(r"\s+", " ", stmt.strip().lower())[:100]
            if item_id in seen_ids or key in seen_prefixes:
                continue
            dom = infer_domain(stmt)
            seen_ids.add(item_id)
            seen_prefixes.add(key)
            pool.append({
                "id": item_id,
                "source": f"NuminaMath-{src}",
                "domain": dom,
                "statement": stmt.strip(),
                "reference_proof": sol.strip(),
                "tier_hint": "transfer" if src == "olympiads" else "mixed",
            })
            added += 1
        if offset % 2000 == 0:
            print(f"  offset={offset} -> pool={len(pool)} (+{added})", flush=True)

    pool_path.write_text(json.dumps(pool, indent=2))
    print(f"Done! Added {added} items -> total={len(pool)} | domains={Counter(x['domain'] for x in pool)}", flush=True)


if __name__ == "__main__":
    main()
