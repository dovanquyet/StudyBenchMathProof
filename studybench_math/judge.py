"""Milestone-decomposed rubric judge for StudyBench-MathProof."""

import json
import os
import re
from typing import Any, Dict

from studybench_math.llm_client import LLMClient
from studybench_math.schemas import OlympiadProblem


def strip_code_fences(text: str) -> str:
    raw = text.strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        raw = "\n".join(lines).strip()
    return raw


def extract_json_object(text: str) -> Dict[str, Any]:
    """Robustly parse a JSON object from LLM output, tolerating fences and prose."""
    cleaned = strip_code_fences(text)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if m:
        candidate = m.group(0)
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            # Escape stray backslashes often produced by LaTeX inside JSON strings
            fixed = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", candidate)
            obj = json.loads(fixed)
            if isinstance(obj, dict):
                return obj
    raise json.JSONDecodeError("No valid JSON object found", cleaned, 0)


def judge_proof(
    client: LLMClient,
    problem: OlympiadProblem,
    candidate_proof: str,
    judge_model: str = "",
    max_tokens: int = 16384,
) -> Dict[str, Any]:
    """Evaluate a proof against atomic milestones and strict logical validity."""
    model = judge_model or os.environ.get("JUDGE_MODEL_NAME", "DeepSeek-V4.1-Flash")
    if not candidate_proof.strip():
        return {
            "milestone_passed": [False] * len(problem.milestones),
            "fatal_flaws": ["Empty proof output."],
            "verdict": "FAIL",
            "summary": "No proof was produced.",
        }

    milestones_str = "\n".join(f"{i+1}. {m}" for i, m in enumerate(problem.milestones))
    prompt = f"""You are a strict Olympiad grader. Evaluate the candidate proof against the problem and required logical milestones.

Problem:
{problem.statement}

Required Logical Milestones:
{milestones_str}

Candidate Proof:
{candidate_proof}

Instructions:
1. Check every mathematical step for logical validity, hidden assumptions, reversed inequalities, division by zero, or missing edge cases.
2. Mark verdict as "FAIL" if ANY fatal mathematical error or unproved leap exists.
3. Output ONLY valid JSON (escape any backslashes as \\\\, or use plain text instead of LaTeX) with keys:
   - "milestone_passed": list of booleans (length {len(problem.milestones)})
   - "fatal_flaws": list of strings (empty if none)
   - "verdict": "PASS" or "FAIL"
   - "summary": 1-2 sentence explanation
"""
    for attempt in range(2):
        res = client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.0,
        )
        try:
            parsed = extract_json_object(res["content"])
            parsed["elapsed_s"] = res["elapsed_s"]
            return parsed
        except json.JSONDecodeError:
            if attempt == 0:
                continue
            return {
                "verdict": "PARSE_ERROR",
                "fatal_flaws": ["Judge output was not valid JSON."],
                "raw": res["content"][:500],
                "elapsed_s": res["elapsed_s"],
            }
    return {"verdict": "PARSE_ERROR", "fatal_flaws": ["Unreachable"]}
