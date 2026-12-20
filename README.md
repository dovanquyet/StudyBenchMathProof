# StudyBench-MathProof

A textbook-to-olympiad benchmark for **Math Theorem Proving** (Algebra, Number Theory, Combinatorics — excluding Geometry), extending [StudyBench](https://arxiv.org/html/2609.00787) with **multi-level theorem dependency hierarchies** and **milestone-decomposed rubric verification**.

## Architecture

1. **Closed-World Textbook Corpus (`Level 0 -> Level 1 -> Level 2`):**
   - **Level 0:** Definitions, axioms, elementary identities.
   - **Level 1:** Canonical named theorems & lemmas proved in textbooks (e.g., LTE, Cauchy-Schwarz, Pigeonhole).
   - **Level 2 (Application Set):** Hard end-of-chapter textbook proofs combining Level 1 theorems.
2. **Olympiad Transfer Set (`Level 3+`):**
   - Proof-based competition problems (IMO, IMO Shortlist, Putnam, USAMO) annotated with their **Theorem Dependency DAG** ($d \ge 2$).
3. **StudyBench Curation Guarantees:**
   - **Capability Gap Filter:** Retain problems outside the base model's reliable `pass@k` baseline.
   - **Reachability Certification:** Retain problems solvable at high `pass@k` when given their oracle textbook dependency DAG as in-context guidance.
4. **Milestone-Decomposed Verification:**
   - Every problem's reference proof is decomposed into atomic logical milestones derived from its dependency DAG and graded by a calibrated judge (`DeepSeek-V4.1-Flash`).

## Environment Variables

```bash
export MODEL_NAME=gpt-oss-120b
export JUDGE_MODEL_NAME=DeepSeek-V4.1-Flash
export LITELLM_BASE_URL="https://llm-api.arc.vt.edu/api/v1"
export LITELLM_API_KEY="sk-..."
```

## Quick Start

```bash
# Run the pilot test
python3 pilot/run_pilot.py

# Run pipeline dry-run validation
python3 -m studybench_math.curation --dry-run
```
