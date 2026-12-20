"""Data schemas for StudyBench-MathProof (Non-Geometry: Algebra, Number Theory, Combinatorics)."""

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional

Domain = Literal["Algebra", "Number Theory", "Combinatorics"]


@dataclass
class TheoremNode:
    """A single mathematical unit in the closed-world textbook corpus."""
    id: str
    level: int  # 0 = Definition/Axiom, 1 = Textbook Theorem, 2 = Composite Lemma / Exercise
    domain: Domain
    title: str
    statement: str
    proof: str
    prerequisites: List[str] = field(default_factory=list)  # IDs of lower-level TheoremNodes
    source_ref: str = ""


@dataclass
class OlympiadProblem:
    """An Olympiad proof problem (Transfer Set candidate) grounded in the Theorem DAG."""
    id: str
    domain: Domain
    source: str
    statement: str
    reference_proof: str
    dependency_ids: List[str]  # IDs of Level 1 / Level 2 TheoremNodes required
    depth: int  # Longest path length in the dependency DAG (>= 2)
    milestones: List[str]  # Atomic logical milestones for rubric grading


@dataclass
class CurationResult:
    """Tracks StudyBench Capability Gap + Reachability Certification for a problem."""
    problem_id: str
    depth: int
    baseline_pass_at_k: float
    oracle_guided_pass_at_k: float
    retained: bool
    reason: str
    partial_guided_pass_at_k: Optional[float] = None
