# StudyBench-MathProof Scaled Curation Summary

* **Target Model:** `gpt-oss-120b` (`reasoning_effort="low"`)
* **Judge Model:** `DeepSeek-V4.1-Flash` (60-question validation: `TNR=100.0%`, `FPR=0.0%`, `NT/Alg Acc=92.5%`, `kappa=0.850`)
* **Naive Guidance:** Textbook Theorem DAG + Structured 3–4 Step Proof Plan (`pass@3` early-stopping)

## 1. Unfiltered vs. Filtered Transfer Set

| Split | Samples (`n`) | Zero-Shot Baseline (%) | Naive Guidance (%) | Guidance Gap (pp) |
| :--- | :---: | :---: | :---: | :---: |
| **Unfiltered Evaluated Pool** | 294 | 20.1% (59/294) | 61.2% (180/294) | +41.2 |
| **Filtered Transfer Set (strict)** | **102** | **0.0%** (0/102) | **100.0%** (102/102) | **+100.0** |

## 2. Filtered Transfer Set Breakdown (`n=102`)

* **Domains:** Algebra = **56**, Number Theory = **46**
* **Sources:** {'NuminaMath-olympiads': 64, 'NuminaMath-aops_forum': 19, 'IMO-ProofBench': 5, 'Nemotron-IMO-Bench': 14}
* **Dependency Depth:** {2: 102}
* **Naive Guidance Attempts Needed (`pass@3`):** {1: 80, 2: 14, 3: 8}
