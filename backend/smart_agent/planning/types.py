from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ExecutionStep:
    """Represents a single step in the execution plan."""

    action: str
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecutionPlan:
    """Structured plan emitted by the planner."""

    steps: List[ExecutionStep] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecutionResult:
    """Result of executing a plan."""

    response: Any
    artifacts: Dict[str, Any] = field(default_factory=dict)
    logs: List[str] = field(default_factory=list)


@dataclass
class ValidationResult:
    """Critic validation outcome."""

    is_valid: bool
    feedback: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)
