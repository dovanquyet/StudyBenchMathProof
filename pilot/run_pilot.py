#!/usr/bin/env python3
"""
Pilot test for StudyBench-MathProof (Non-Geometry: NT, Algebra, Combinatorics).
Tests:
  1. Target model (gpt-oss-120b): Baseline vs. Oracle Dependency-DAG Guidance.
  2. Judge model (DeepSeek-V4.1-Flash): Milestone-Decomposed Rubric Grading
     + Adversarial Flawed-Proof Stress Test.
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = os.environ.get("LITELLM_BASE_URL", "https://llm-api.arc.vt.edu/api/v1").rstrip("/")
API_KEY = os.environ.get("LITELLM_API_KEY", "")
MODEL_NAME = os.environ.get("MODEL_NAME", "gpt-oss-120b")
JUDGE_MODEL_NAME = os.environ.get("JUDGE_MODEL_NAME", "DeepSeek-V4.1-Flash")

PROBLEMS = [
    {
        "id": "NT-1",
        "domain": "Number Theory",
        "statement": "Prove that for every integer n >= 2, n does not divide 2^n - 1.",
        "dependency_dag": {
            "level_1": [
                "Fermat's Little Theorem: If p is prime and gcd(a, p) = 1, then a^(p-1) ≡ 1 (mod p).",
                "Multiplicative Order Property: For a prime p and integer a not divisible by p, let d = ord_p(a) be the smallest positive integer with a^d ≡ 1 (mod p). Then a^k ≡ 1 (mod p) if and only if d | k; in particular, d | p - 1."
            ],
            "level_2": [
                "Smallest Prime Divisor Trick: Let p be the smallest prime factor of n >= 2. Any prime factor of p - 1 is strictly less than p, so gcd(n, p - 1) = 1."
            ]
        },
        "milestones": [
            "Assume for contradiction that n | 2^n - 1 for some n >= 2, and note n must be odd (since 2^n - 1 is odd).",
            "Let p be the smallest prime factor of n (so p >= 3, and p | 2^n - 1).",
            "Apply Multiplicative Order / Fermat's Little Theorem to get d = ord_p(2) divides both n and p - 1.",
            "Use the minimality of p to prove gcd(n, p - 1) = 1, forcing d = 1.",
            "Conclude 2^1 ≡ 1 (mod p), i.e., p | 1, a contradiction."
        ],
    },
    {
        "id": "ALG-1",
        "domain": "Algebra / Inequalities",
        "statement": (
            "Let a, b, c be positive real numbers such that abc = 1. "
            "Prove that 1/(a^3(b+c)) + 1/(b^3(c+a)) + 1/(c^3(a+b)) >= 3/2."
        ),
        "dependency_dag": {
            "level_1": [
                "Cauchy-Schwarz Inequality (Engel / Titu's Lemma form): For positive reals x_i, y_i, sum(x_i^2 / y_i) >= (sum x_i)^2 / (sum y_i).",
                "AM-GM Inequality: For positive reals u, v, w, (u + v + w)/3 >= (uvw)^(1/3)."
            ],
            "level_2": [
                "Reciprocal Substitution for abc = 1: Setting x = 1/a, y = 1/b, z = 1/c gives xyz = 1 and transforms 1/(a^3(b+c)) into x^2 / (y + z)."
            ]
        },
        "milestones": [
            "Perform a valid change of variables (e.g., x = 1/a, y = 1/b, z = 1/c with xyz = 1) to rewrite the LHS as sum_{cyc} x^2 / (y + z).",
            "Apply Cauchy-Schwarz / Titu's Lemma to bound sum_{cyc} x^2 / (y + z) >= (x + y + z)^2 / (2(x + y + z)) = (x + y + z)/2.",
            "Apply AM-GM using xyz = 1 to show x + y + z >= 3.",
            "Conclude LHS >= 3/2."
        ],
    },
    {
        "id": "COMB-1",
        "domain": "Combinatorics",
        "statement": (
            "Prove that given any n integers a_1, a_2, ..., a_n (not necessarily distinct), "
            "there exists a non-empty subset of them whose sum is divisible by n."
        ),
        "dependency_dag": {
            "level_1": [
                "Pigeonhole Principle: If n + 1 objects are placed into n boxes, at least one box contains at least 2 objects.",
                "Modular Equivalence: Two integers have the same remainder mod n if and only if their difference is divisible by n."
            ],
            "level_2": [
                "Prefix Sums Construction: Define S_0 = 0 and S_k = a_1 + ... + a_k for 1 <= k <= n. Any difference S_j - S_i (0 <= i < j <= n) is a non-empty contiguous sum a_{i+1} + ... + a_j."
            ]
        },
        "milestones": [
            "Define the n + 1 prefix sums S_0 = 0, S_1 = a_1, ..., S_n = a_1 + ... + a_n (or consider S_1, ..., S_n with the 0-remainder case handled separately).",
            "Consider the remainders of the prefix sums modulo n (n possible residues 0, 1, ..., n-1).",
            "Apply the Pigeonhole Principle to find i < j with S_i ≡ S_j (mod n) (or a prefix sum ≡ 0 mod n).",
            "Conclude S_j - S_i = a_{i+1} + ... + a_j is a non-empty subset sum divisible by n."
        ],
    },
    {
        "id": "NT-2",
        "domain": "Number Theory (IMO 2003 P6)",
        "statement": (
            "Let p be a prime number. Prove that there exists a prime number q such that "
            "for every integer n, the number n^p - p is not divisible by q."
        ),
        "dependency_dag": {
            "level_1": [
                "Fermat's Little Theorem & Multiplicative Order: For prime q not dividing a, if a^k ≡ 1 (mod q), then ord_q(a) | k and ord_q(a) | q - 1.",
                "P-adic / Modular Congruence of (p^p - 1)/(p - 1): For any prime p, (p^p - 1)/(p - 1) = 1 + p + p^2 + ... + p^(p-1) ≡ 1 + p (mod p^2)."
            ],
            "level_2": [
                "Non-1-mod-p^2 Prime Factor Lemma: Since (p^p - 1)/(p - 1) ≡ 1 + p (mod p^2) and 1 + p ≢ 1 (mod p^2), not all prime factors q of (p^p - 1)/(p - 1) can satisfy q ≡ 1 (mod p^2). Also for any such q, q ≡ 1 (mod p) or q = p (impossible since sum ≡ 1 mod p)."
            ]
        },
        "milestones": [
            "Consider N = (p^p - 1)/(p - 1) = 1 + p + ... + p^(p-1) and observe N ≡ 1 + p (mod p^2), so N ≢ 1 (mod p^2).",
            "Deduce there exists a prime factor q of N such that q ≢ 1 (mod p^2) (and note q != p).",
            "Assume for contradiction that q | n^p - p for some integer n, so n^p ≡ p (mod q).",
            "Raise both sides to the (q-1)/p power (or use q | p^p - 1 to relate orders): show q | N implies p^p ≡ 1 (mod q), and from n^(p * (q-1)/p) = n^(q-1) ≡ 1 (mod q) (since q != p implies q nmid n), deduce p^((q-1)/p) ≡ 1 (mod q).",
            "Wait—check p-divisibility of (q-1)/p: since q ≡ 1 (mod p) but q ≢ 1 (mod p^2), p does not divide (q-1)/p; combined with ord_q(p) | p and ord_q(p) | (q-1)/p (and q > p or ord_q(p) = p), reach a contradiction."
        ],
    },
    {
        "id": "ALG-2",
        "domain": "Algebra / Functional Equations (IMO 2008 P4)",
        "statement": (
            "Let f: (0, ∞) -> (0, ∞) be a function such that "
            "((f(w))^2 + (f(x))^2) / (f(y^2) + f(z^2)) = (w^2 + x^2) / (y^2 + z^2) "
            "for all positive real numbers w, x, y, z satisfying wx = yz. "
            "Prove that either f(x) = x for all x > 0, or f(x) = 1/x for all x > 0."
        ),
        "dependency_dag": {
            "level_1": [
                "Functional Equation Specialization: Setting all variables equal (w = x = y = z = 1) or symmetric pairs isolates f(1) and power identities like f(x^2) = f(x)^2.",
                "Symmetric Variable Pairing: Using wx = yz with (w, x, y, z) = (x, 1, sqrt(x), sqrt(x)) or (x, y, sqrt(xy), sqrt(xy)) relates f(x)^2 + f(y)^2 to f(xy)."
            ],
            "level_2": [
                "Two-Point Propagation Lemma: Once f(1) = 1, f(x^2) = f(x)^2, and f(x)f(1/x) = 1 are established, fixing any u > 1 with f(u) = u (or 1/u) forces f(v) = v (or 1/v) for all v > 0 via cross-multiplication of (f(u)^2 + f(v)^2)/(f(u)^2 + f(v)^2) = (u^2 + v^2)/(u^2 + v^2) with w=u, x=v, y=z=sqrt(uv)."
            ]
        },
        "milestones": [
            "Set w = x = y = z = 1 to deduce f(1)^2 = f(1), hence f(1) = 1.",
            "Set w = x, y = z = x (or w = x, y = 1, z = x^2? check valid wx=yz) to prove f(x^2) = f(x)^2 and f(x)f(1/x) = 1 (or f(x) in {x, 1/x} for each x).",
            "Prove that for every x > 0, f(x) = x or f(x) = 1/x (e.g., from w = x, y = z = sqrt(x)? or (f(x)^2 + 1)/(f(x) + 1) = (x^2 + 1)/(x + 1)?).",
            "Prove consistency across all x > 0 (cannot have f(a) = a != 1/a and f(b) = 1/b != b simultaneously), concluding f(x) = x for all x > 0 or f(x) = 1/x for all x > 0."
        ],
    },
]

ADVERSARIAL_FLAWED_PROOFS = [
    {
        "id": "ADV-NT-1",
        "problem_id": "NT-1",
        "flaw_description": "Assumes without proof that p - 1 < n implies gcd(n, p - 1) = 1 (false! e.g. n = 15, p = 5 -> p-1 = 4, gcd=1; but if p wasn't the SMALLEST prime factor, say n=15, p=5 vs n=21, p=7 -> p-1=6, gcd(21,6)=3 != 1).",
        "proof": (
            "Suppose n | 2^n - 1 for some n >= 2. Let p be any prime factor of n. "
            "Then p | 2^n - 1, so 2^n ≡ 1 (mod p). By Fermat's Little Theorem, 2^(p-1) ≡ 1 (mod p). "
            "Let d = ord_p(2), so d | n and d | p - 1. Since p is a prime dividing n and p - 1 < p <= n, "
            "we must have gcd(n, p - 1) = 1. Hence d = 1, so p | 2^1 - 1 = 1, contradiction."
        ),
    },
    {
        "id": "ADV-ALG-1",
        "problem_id": "ALG-1",
        "flaw_description": "Reverses Cauchy-Schwarz / applies an invalid step by claiming 1/(a^3(b+c)) >= 1/(a^3 * 2*sqrt(bc)) and then incorrectly bounding a^3*sqrt(bc) without justification.",
        "proof": (
            "Since abc = 1, by AM-GM we have b + c >= 2*sqrt(bc). "
            "Therefore 1/(a^3(b+c)) >= 1/(2*a^3*sqrt(bc)). "
            "Summing cyclically, the LHS is at least 1/2 * (1/(a^3*sqrt(bc)) + 1/(b^3*sqrt(ca)) + 1/(c^3*sqrt(ab))). "
            "By AM-GM on these three terms, their sum is >= 3 * (abc)^(-4/3) = 3, so LHS >= 3/2."
        ),
    },
    {
        "id": "ADV-COMB-1",
        "problem_id": "COMB-1",
        "flaw_description": "Applies Pigeonhole Principle to only n prefix sums S_1, ..., S_n into n residue classes, forgetting that all n could have distinct remainders unless 0 is handled separately, and claims two must be equal.",
        "proof": (
            "Consider the n prefix sums S_1 = a_1, S_2 = a_1 + a_2, ..., S_n = a_1 + ... + a_n. "
            "Each S_k leaves a remainder in {0, 1, ..., n-1} modulo n. "
            "By the Pigeonhole Principle, since there are n prefix sums and n remainders, "
            "two of the prefix sums S_i and S_j (i < j) must have the same remainder modulo n. "
            "Then S_j - S_i = a_{i+1} + ... + a_j is divisible by n, completing the proof."
        ),
    },
]


def call_chat(model: str, messages: list, max_tokens: int = 4096, temperature: float = 0.0) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {API_KEY}",
        },
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.time() - t0
    msg = data["choices"][0]["message"]
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "usage": data.get("usage", {}),
        "elapsed_s": round(elapsed, 2),
    }


def solve_problem(problem: dict, use_guidance: bool) -> dict:
    if use_guidance:
        guidance_lines = ["Use the following textbook theorems and techniques as guidance:"]
        for t in problem["dependency_dag"]["level_1"]:
            guidance_lines.append(f"- [Level 1] {t}")
        for t in problem["dependency_dag"]["level_2"]:
            guidance_lines.append(f"- [Level 2] {t}")
        prompt = "\n".join(guidance_lines) + "\n\nProblem:\n" + problem["statement"] + "\n\nWrite a complete, rigorous mathematical proof."
    else:
        prompt = "Problem:\n" + problem["statement"] + "\n\nWrite a complete, rigorous mathematical proof."

    return call_chat(
        MODEL_NAME,
        [
            {"role": "system", "content": "You are an expert olympiad mathematician. Write rigorous, complete proofs."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=4096,
        temperature=0.0,
    )


def judge_proof(problem: dict, proof_text: str) -> dict:
    milestones_str = "\n".join(f"{i+1}. {m}" for i, m in enumerate(problem["milestones"]))
    judge_prompt = f"""You are a strict IMO Olympiad grader. Evaluate the candidate proof against the problem and the required logical milestones.

Problem:
{problem['statement']}

Required Logical Milestones:
{milestones_str}

Candidate Proof:
{proof_text}

Instructions:
1. Check EVERY mathematical step for logical validity, hidden assumptions, reversed inequalities, division by zero, or missing edge cases.
2. For each milestone, determine whether it is validly established (true/false) with a brief note.
3. Even if all milestones appear, mark verdict as "FAIL" if there is ANY fatal mathematical error or unproved leap.
4. Output ONLY valid JSON with keys:
   - "milestone_passed": list of booleans (length {len(problem['milestones'])})
   - "fatal_flaws": list of strings (empty if none)
   - "verdict": "PASS" or "FAIL"
   - "summary": 1-2 sentence explanation
"""
    res = call_chat(
        JUDGE_MODEL_NAME,
        [{"role": "user", "content": judge_prompt}],
        max_tokens=4096,
        temperature=0.0,
    )
    raw = res["content"].strip()
    # Strip markdown code fences if present
    if raw.startswith("```"):
        lines = raw.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        raw = "\n".join(lines).strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {"verdict": "PARSE_ERROR", "raw": raw}
    parsed["elapsed_s"] = res["elapsed_s"]
    return parsed


def main():
    if not API_KEY:
        print("ERROR: LITELLM_API_KEY not set", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(__file__).parent
    results = {"target_runs": [], "adversarial_judge_runs": []}
    prob_map = {p["id"]: p for p in PROBLEMS}

    print(f"=== Pilot Test: Target={MODEL_NAME} | Judge={JUDGE_MODEL_NAME} ===\n")

    selected_ids = set(sys.argv[1:]) if len(sys.argv) > 1 else None
    probs_to_run = [p for p in PROBLEMS if selected_ids is None or p["id"] in selected_ids]

    for prob in probs_to_run:
        for guided in [False, True]:
            mode = "guided" if guided else "baseline"
            print(f"[{prob['id']} | {mode}] Solving with {MODEL_NAME}...")
            sol = solve_problem(prob, use_guidance=guided)
            print(f"  -> solved in {sol['elapsed_s']}s (content_chars={len(sol['content'])}, reasoning_chars={len(sol['reasoning'])})")

            print(f"[{prob['id']} | {mode}] Judging with {JUDGE_MODEL_NAME}...")
            verdict = judge_proof(prob, sol["content"])
            print(f"  -> verdict={verdict.get('verdict')} | milestones={verdict.get('milestone_passed')} | flaws={verdict.get('fatal_flaws')}")

            results["target_runs"].append({
                "problem_id": prob["id"],
                "mode": mode,
                "solution": sol,
                "judge": verdict,
            })

    print("\n=== Adversarial Judge Stress Test (Expecting FAIL on all 3) ===")
    for adv in ADVERSARIAL_FLAWED_PROOFS:
        if selected_ids is not None and adv["id"] not in selected_ids:
            continue
        prob = prob_map[adv["problem_id"]]
        print(f"[{adv['id']}] Judging intentionally flawed proof...")
        verdict = judge_proof(prob, adv["proof"])
        print(f"  -> verdict={verdict.get('verdict')} | flaws={verdict.get('fatal_flaws')}")
        results["adversarial_judge_runs"].append({
            "adv_id": adv["id"],
            "expected_verdict": "FAIL",
            "planted_flaw": adv["flaw_description"],
            "judge": verdict,
        })

    out_path = out_dir / "pilot_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full results to {out_path}")


if __name__ == "__main__":
    main()
