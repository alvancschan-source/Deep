from __future__ import annotations

import re
from collections import deque
from collections.abc import Sequence

from z3 import And, Bool, Implies, Not, Solver, unsat

from plugin_base import LogicEngine, ProofResult, ProofStep


class Z3PyDatalogEngine(LogicEngine):
    def _normalize(self, statement: str) -> str:
        text = " ".join(statement.strip().casefold().split())
        match = re.fullmatch(r"if (.+?) then (.+)", text)
        if match:
            return f"{match.group(1)} -> {match.group(2)}"
        return text

    def _atom(self, name: str) -> object:
        return Bool(re.sub(r"\W+", "_", name.strip()))

    def _expression(self, statement: str) -> object:
        normalized = self._normalize(statement)
        if " -> " in normalized:
            left, right = normalized.split(" -> ", 1)
            return Implies(self._expression(left), self._expression(right))
        if " and " in normalized:
            return And(*(self._expression(part) for part in normalized.split(" and ")))
        if normalized.startswith("not "):
            return Not(self._expression(normalized[4:]))
        return self._atom(normalized)

    def check_consistency(self, statements: Sequence[str]) -> bool:
        solver = Solver()
        solver.add(*(self._expression(statement) for statement in statements))
        return bool(solver.check() != unsat)

    def prove(self, conclusion: str, statements: Sequence[str]) -> ProofResult:
        normalized_statements = tuple(self._normalize(statement) for statement in statements)
        normalized_conclusion = self._normalize(conclusion)
        consistent = self.check_consistency(normalized_statements)
        if not consistent:
            return ProofResult(False, normalized_conclusion, consistent=False)

        solver = Solver()
        solver.add(*(self._expression(statement) for statement in normalized_statements))
        solver.add(Not(self._expression(normalized_conclusion)))
        entailed = solver.check() == unsat
        steps = self._proof_steps(normalized_conclusion, normalized_statements) if entailed else ()
        return ProofResult(entailed, normalized_conclusion, steps, consistent=True)

    def _proof_steps(
        self, conclusion: str, statements: Sequence[str]
    ) -> tuple[ProofStep, ...]:
        known: set[str] = set()
        derivations: dict[str, ProofStep] = {}
        rules: list[tuple[tuple[str, ...], str]] = []
        for statement in statements:
            if " -> " in statement:
                premise, result = statement.split(" -> ", 1)
                rules.append((tuple(premise.split(" and ")), result))
            else:
                known.add(statement)
                derivations[statement] = ProofStep(statement, (), "asserted")

        queue = deque(known)
        while queue:
            queue.popleft()
            for premises, result in rules:
                if result not in known and all(premise in known for premise in premises):
                    known.add(result)
                    derivations[result] = ProofStep(result, premises, "modus ponens")
                    queue.append(result)

        if conclusion not in derivations:
            return (ProofStep(conclusion, tuple(statements), "z3 entailment"),)

        ordered: list[ProofStep] = []
        visited: set[str] = set()

        def visit(item: str) -> None:
            if item in visited:
                return
            visited.add(item)
            step = derivations[item]
            for premise in step.premises:
                if premise in derivations:
                    visit(premise)
            ordered.append(step)

        visit(conclusion)
        return tuple(ordered)

    def explain(self, result: ProofResult) -> tuple[dict[str, object], ...]:
        return tuple(
            {"conclusion": step.conclusion, "premises": step.premises, "rule": step.rule}
            for step in result.steps
        )
