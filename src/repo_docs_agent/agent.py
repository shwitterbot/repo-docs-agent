"""Run a bounded search/read/answer loop against an in-memory index."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Protocol

from .index import Evidence, Hit, Index

MIN_COVERAGE = 0.4
MAX_STEPS = 4


class Action(StrEnum):
    SEARCH = "search"
    READ = "read"
    ANSWER = "answer"
    ABSTAIN = "abstain"


class Stage(StrEnum):
    START = "start"
    SEARCHED = "searched"
    READ = "read"


@dataclass(frozen=True)
class State:
    query: str
    stage: Stage = Stage.START
    explicit: str | None = None
    known_file: bool = False
    hits: tuple[Hit, ...] = ()

    @property
    def supported(self) -> bool:
        return bool(self.hits and self.hits[0].coverage >= MIN_COVERAGE)


class Policy(Protocol):
    def choose(self, state: State) -> Action: ...


class RulesPolicy:
    """A deterministic baseline using the same tools and evidence gate."""

    def choose(self, state: State) -> Action:
        if state.stage == Stage.START:
            return Action.READ if state.explicit else Action.SEARCH
        if not state.supported:
            return Action.ABSTAIN
        return Action.READ if state.stage == Stage.SEARCHED else Action.ANSWER


@dataclass(frozen=True)
class Step:
    action: Action
    observation: str


@dataclass(frozen=True)
class Result:
    status: str
    evidence: Evidence | None
    trace: tuple[Step, ...]
    reason: str = ""


def run(index: Index, policy: Policy, query: str) -> Result:
    explicit = index.explicit_file(query)
    state = State(query, explicit=explicit, known_file=explicit in index.documents)
    trace = []

    for _ in range(MAX_STEPS):
        action = policy.choose(state)

        if action == Action.SEARCH and state.stage == Stage.START:
            hits = tuple(index.ranked(query))
            trace.append(Step(action, f"candidate lines: {len(hits)}"))
            state = replace(state, stage=Stage.SEARCHED, hits=hits)
        elif action == Action.READ and state.stage in {Stage.START, Stage.SEARCHED}:
            path = state.explicit
            if path is None and state.stage == Stage.SEARCHED and state.hits:
                path = state.hits[0].evidence.path
            if path is None:
                trace.append(Step(action, "no document selected"))
                return Result("abstained", None, tuple(trace), "No document was selected.")
            hits = tuple(index.ranked(query, path=path))
            trace.append(Step(action, f"{path}, matching lines: {len(hits)}"))
            state = replace(state, stage=Stage.READ, hits=hits)
        elif action == Action.ANSWER and state.stage == Stage.READ and state.supported:
            evidence = state.hits[0].evidence
            trace.append(Step(action, evidence.citation))
            return Result("answered", evidence, tuple(trace))
        elif action == Action.ABSTAIN:
            trace.append(Step(action, "no sufficiently supported answer"))
            return Result("abstained", None, tuple(trace), "No sufficiently matching documentation.")
        else:
            trace.append(Step(action, f"blocked in state {state.stage}"))
            return Result("abstained", None, tuple(trace), "The selected action lacked evidence or was out of sequence.")

    return Result("abstained", None, tuple(trace), "Step budget exhausted.")
