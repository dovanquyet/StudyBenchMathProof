"""EvoSkills (Self-Evolving Modular Skill Library) for StudyBench-MathProof.

Discovers, refines, and stores reusable, structured mathematical proof skills
from the closed-world textbook corpus and training failure reflections.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

from studybench_math.judge import judge_proof, strip_code_fences
from studybench_math.llm_client import LLMClient
from studybench_math.schemas import OlympiadProblem, TheoremNode


def bootstrap_skills_from_textbook(
    client: LLMClient,
    bank: List[TheoremNode],
    model: str,
) -> List[Dict[str, Any]]:
    """Distill initial modular proof skills from the closed-world textbook theorems."""
    by_domain: Dict[str, List[TheoremNode]] = {}
    for n in bank:
        by_domain.setdefault(n.domain, []).append(n)

    skills: List[Dict[str, Any]] = []
    for domain, nodes in by_domain.items():
        nodes_str = "\n".join(f"- [{n.id} | L{n.level}] {n.title}: {n.statement}" for n in nodes)
        prompt = f"""You are building a modular mathematical problem-solving skill library from a textbook chapter on {domain}.

Textbook Theorems:
{nodes_str}

Extract 2 reusable, structured proof skills that capture how to recognize and apply these theorems.
Output ONLY a valid JSON list of objects, each with keys:
- "id": short snake_case identifier
- "domain": "{domain}"
- "trigger": when to apply this skill (problem pattern)
- "theorem_refs": list of theorem IDs used
- "proof_pattern": step-by-step tactical recipe (2-4 sentences)
- "pitfalls": common edge cases or traps to avoid
"""
        res = client.chat(model=model, messages=[{"role": "user", "content": prompt}], max_tokens=4096, temperature=0.3)
        raw = strip_code_fences(res["content"])
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                skills.extend(parsed)
        except json.JSONDecodeError:
            # Fallback minimal skill if JSON parse fails
            skills.append({
                "id": f"{domain.lower().replace(' ', '_')}_core",
                "domain": domain,
                "trigger": f"Problems in {domain}",
                "theorem_refs": [n.id for n in nodes if n.level >= 1],
                "proof_pattern": "; ".join(f"{n.title}: {n.statement}" for n in nodes if n.level >= 1),
                "pitfalls": "Check edge cases, parity, and equality conditions.",
            })
    return skills


def format_skills_for_problem(skills: List[Dict[str, Any]], domain: str) -> str:
    """Retrieve and format domain-relevant skills for inference."""
    relevant = [s for s in skills if s.get("domain") == domain] or skills
    lines = ["Apply the following evolved mathematical proof skills when relevant:"]
    for s in relevant:
        lines.append(
            f"### Skill: {s.get('id')} ({s.get('domain')})\n"
            f"- Trigger: {s.get('trigger')}\n"
            f"- Theorems: {', '.join(s.get('theorem_refs', []))}\n"
            f"- Recipe: {s.get('proof_pattern')}\n"
            f"- Pitfalls: {s.get('pitfalls')}"
        )
    return "\n\n".join(lines)


def refine_skill_from_failure(
    client: LLMClient,
    problem: OlympiadProblem,
    verdict: Dict[str, Any],
    skills: List[Dict[str, Any]],
    bank: List[TheoremNode],
    model: str,
) -> List[Dict[str, Any]]:
    """Analyze a training failure and either refine an existing skill or add a new one."""
    domain_nodes = [n for n in bank if n.domain == problem.domain]
    nodes_str = "\n".join(f"- [{n.id}] {n.title}: {n.statement}" for n in domain_nodes)
    current_json = json.dumps([s for s in skills if s.get("domain") == problem.domain], indent=2)

    prompt = f"""An agent failed on a {problem.domain} training exercise. Update or add ONE skill to fix this gap.

Problem:
{problem.statement}

Judge Feedback:
- Fatal Flaws: {verdict.get('fatal_flaws', [])}
- Summary: {verdict.get('summary', '')}

Available Textbook Theorems:
{nodes_str}

Current Domain Skills:
{current_json}

Output ONLY a single JSON object representing the new or refined skill with keys:
"id", "domain", "trigger", "theorem_refs", "proof_pattern", "pitfalls"."""

    res = client.chat(model=model, messages=[{"role": "user", "content": prompt}], max_tokens=4096, temperature=0.4)
    raw = strip_code_fences(res["content"])
    try:
        new_skill = json.loads(raw)
        if isinstance(new_skill, dict) and "id" in new_skill:
            new_skill["domain"] = problem.domain
            updated = [s for s in skills if s.get("id") != new_skill["id"]]
            updated.append(new_skill)
            return updated
    except json.JSONDecodeError:
        pass
    return skills


def run_evoskills(
    client: LLMClient,
    bank: List[TheoremNode],
    train_items: List[OlympiadProblem],
    target_model: str,
    judge_model: str,
    rounds: int = 2,
    workers: int = 3,
    out_path: Path = None,
) -> Dict[str, Any]:
    """Run EvoSkills: textbook skill distillation + iterative failure-driven refinement."""
    print("[EvoSkills] Bootstrapping initial skill library from textbook corpus...", flush=True)
    skills = bootstrap_skills_from_textbook(client, bank, target_model)
    print(f"  -> Bootstrapped {len(skills)} initial skills.", flush=True)

    history: List[Dict[str, Any]] = []
    for r in range(1, rounds + 1):
        print(f"[EvoSkills] Refinement Round {r}/{rounds}...", flush=True)

        def _eval_one(prob: OlympiadProblem):
            skill_ctx = format_skills_for_problem(skills, prob.domain)
            sol = client.chat(
                model=target_model,
                messages=[
                    {"role": "system", "content": "You are an expert olympiad mathematician. Use the provided proof skills to write a complete, rigorous proof."},
                    {"role": "user", "content": f"{skill_ctx}\n\nProblem:\n{prob.statement}\n\nWrite a complete, rigorous proof."},
                ],
                max_tokens=8192,
                temperature=0.0,
            )
            verdict = judge_proof(client, prob, sol["content"], judge_model=judge_model, max_tokens=6144)
            print(f"    [EvoSkills] {prob.id} -> {verdict.get('verdict')} ({sol['elapsed_s']}s)", flush=True)
            return prob, verdict

        with ThreadPoolExecutor(max_workers=workers) as ex:
            eval_results = list(ex.map(_eval_one, train_items))

        passes = 0
        for prob, verdict in eval_results:
            if verdict.get("verdict") == "PASS":
                passes += 1
            else:
                print(f"  -> Failed {prob.id}, refining skill library...", flush=True)
                skills = refine_skill_from_failure(client, prob, verdict, skills, bank, target_model)
        rate = passes / len(train_items)
        history.append({"round": r, "train_pass_rate": rate, "num_skills": len(skills)})
        print(f"  -> Round {r} train_pass_rate={rate:.2f} (skills={len(skills)})", flush=True)

    artifact = {
        "method": "EvoSkills",
        "skills": skills,
        "history": history,
    }
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(artifact, indent=2))
    return artifact
