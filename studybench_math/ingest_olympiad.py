#!/usr/bin/env python3
"""Ingest non-geometry Olympiad proof problems from HuggingFace Datasets Server."""

import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

GEOM_PAT = re.compile(
    r"\b(triangle|circle|circumcircle|incircle|excircle|orthocenter|circumcenter|incenter|"
    r"centroid|angle|perpendicular|parallel|tangent|chord|secant|polygon|quadrilateral|"
    r"pentagon|hexagon|tetrahedron|sphere|trapezoid|parallelogram|bisector|altitude|"
    r"collinear|concyclic|isosceles|equilateral|rhombus|hypotenuse|diameter|radius|arc)\b",
    re.IGNORECASE,
)
PROOF_PAT = re.compile(r"\b(prove\s+that|show\s+that|prove\s+the|determine\s+all|find\s+all)\b", re.IGNORECASE)


def fetch_hf_rows(dataset: str, split: str, offset: int, length: int = 100) -> List[Dict[str, Any]]:
    url = f"https://datasets-server.huggingface.co/rows?dataset={dataset}&config=default&split={split}&offset={offset}&length={length}"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                data = json.loads(r.read().decode("utf-8"))
            return [row["row"] for row in data.get("rows", [])]
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    return []


def infer_domain(text: str, hint: str = "") -> str:
    h = hint.lower()
    if "number" in h:
        return "Number Theory"
    if "comb" in h:
        return "Combinatorics"
    if "alg" in h:
        return "Algebra"
    t = text.lower()
    if any(k in t for k in ["divis", "prime", "modulo", "mod ", "gcd", "integer", "congruen"]):
        return "Number Theory"
    if any(k in t for k in ["graph", "chessboard", "subset", "coloring", "permutation", "tournament", "grid"]):
        return "Combinatorics"
    return "Algebra"


def is_clean_non_geom_proof(statement: str, solution: str) -> bool:
    if not statement or not solution or len(statement) < 25 or len(solution) < 60:
        return False
    if GEOM_PAT.search(statement) or GEOM_PAT.search(solution):
        return False
    if not PROOF_PAT.search(statement):
        return False
    return True


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pool: List[Dict[str, Any]] = []
    seen_prefixes = set()

    def add_item(item_id: str, source: str, domain: str, statement: str, solution: str, tier_hint: str) -> None:
        key = re.sub(r"\s+", " ", statement.strip().lower())[:100]
        if key in seen_prefixes:
            return
        seen_prefixes.add(key)
        pool.append({
            "id": item_id,
            "source": source,
            "domain": domain,
            "statement": statement.strip(),
            "reference_proof": solution.strip(),
            "tier_hint": tier_hint,
        })

    # 1. nvidia/Nemotron-IMO-Bench (200 rows)
    print("Fetching nvidia/Nemotron-IMO-Bench...", flush=True)
    for offset in [0, 100]:
        for row in fetch_hf_rows("nvidia%2FNemotron-IMO-Bench", "test", offset, 100):
            subj = (row.get("subject") or "").lower()
            if "geom" in subj:
                continue
            stmt, sol = row.get("problem", ""), row.get("proof", "")
            if is_clean_non_geom_proof(stmt, sol):
                add_item(f"NEMO_{row.get('id')}", "Nemotron-IMO-Bench", infer_domain(stmt, subj), stmt, sol, "transfer")

    # 2. Hwilner/imo-proofbench (60 rows)
    print("Fetching Hwilner/imo-proofbench...", flush=True)
    for row in fetch_hf_rows("Hwilner%2Fimo-proofbench", "train", 0, 100):
        cat = (row.get("Category") or "").lower()
        if "geom" in cat:
            continue
        stmt, sol = row.get("Problem", ""), row.get("Solution", "")
        if is_clean_non_geom_proof(stmt, sol):
            add_item(f"IMOPB_{row.get('Problem ID')}", f"IMO-ProofBench ({row.get('Source', '')})", infer_domain(stmt, cat), stmt, sol, "transfer")

    # 3. project-numina/NuminaMath-CoT (scan train batches for olympiads/aops_forum proofs)
    print("Fetching project-numina/NuminaMath-CoT olympiad proofs...", flush=True)
    numina_added = 0
    for offset in range(0, 4000, 100):
        if len(pool) >= 350:
            break
        rows = fetch_hf_rows("project-numina%2FNuminaMath-CoT", "train", offset, 100)
        for idx, row in enumerate(rows):
            src = (row.get("source") or "").lower()
            if src not in ("olympiads", "aops_forum"):
                continue
            stmt, sol = row.get("problem", ""), row.get("solution", "")
            if is_clean_non_geom_proof(stmt, sol):
                add_item(f"NUMINA_{offset+idx}", f"NuminaMath-{src}", infer_domain(stmt), stmt, sol, "transfer" if src == "olympiads" else "mixed")
                numina_added += 1

    out_path = DATA_DIR / "raw_olympiad_pool.json"
    out_path.write_text(json.dumps(pool, indent=2))
    by_dom = {}
    for x in pool:
        by_dom[x["domain"]] = by_dom.get(x["domain"], 0) + 1
    print(f"Saved {len(pool)} clean non-geometry proof problems to {out_path} | domains={by_dom}")


if __name__ == "__main__":
    main()
