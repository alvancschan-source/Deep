from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class TaskSpec:
    raw_text: str
    intent: str
    entities: Mapping[str, str] = field(default_factory=dict)
    propositions: tuple[str, ...] = ()
    confidence: float = 1.0
    language: str = "en"


@dataclass(frozen=True)
class ProofStep:
    conclusion: str
    premises: tuple[str, ...]
    rule: str


@dataclass(frozen=True)
class ProofResult:
    proved: bool
    conclusion: str
    steps: tuple[ProofStep, ...] = ()
    consistent: bool = True


@dataclass(frozen=True)
class ProposedLink:
    source: str
    target: str
    coefficient: float
    evidence_count: int
    validation_score: float | None = None


@dataclass(frozen=True)
class SimulationResult:
    values: Mapping[str, float]
    confidence: float
    residual_entropy: float
    interventions: Mapping[str, float] = field(default_factory=dict)


class LogicEngine(ABC):
    @abstractmethod
    def check_consistency(self, statements: Sequence[str]) -> bool:
        raise NotImplementedError

    @abstractmethod
    def prove(self, conclusion: str, statements: Sequence[str]) -> ProofResult:
        raise NotImplementedError


class CausalEngine(ABC):
    @abstractmethod
    def discover(
        self, factor_ids: Sequence[str], rows: Sequence[Mapping[str, float]]
    ) -> list[ProposedLink]:
        raise NotImplementedError

    @abstractmethod
    def validate(
        self, link: ProposedLink, rows: Sequence[Mapping[str, float]]
    ) -> ProposedLink:
        raise NotImplementedError


class SimulationEngine(ABC):
    @abstractmethod
    def simulate(
        self,
        equations: Mapping[str, Callable[[Mapping[str, float]], float]],
        initial: Mapping[str, float],
        interventions: Mapping[str, float] | None = None,
    ) -> SimulationResult:
        raise NotImplementedError


class SchedulerEngine(ABC):
    @abstractmethod
    def allocate(self, tasks: Sequence[TaskSpec], state: Mapping[str, float]) -> list[TaskSpec]:
        raise NotImplementedError


class NLUEngine(ABC):
    @abstractmethod
    def parse(self, text: str) -> TaskSpec:
        raise NotImplementedError


class NLGEngine(ABC):
    @abstractmethod
    def realize(self, meaning: Mapping[str, object]) -> str:
        raise NotImplementedError
