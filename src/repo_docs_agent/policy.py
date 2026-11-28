"""A deterministic, from-scratch softmax policy trained on labeled states."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

from .agent import Action, Stage, State
from .index import FILE, terms

SCHEMA = 1


@dataclass(frozen=True)
class Example:
    query: str
    stage: Stage
    file_status: str
    supported: bool
    action: Action


def load_examples(path: Path) -> list[Example]:
    examples = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            example = Example(row["query"], Stage(row["stage"]), row["file_status"],
                              row["supported"], Action(row["action"]))
            if (not isinstance(example.query, str) or not example.query.strip()
                    or example.file_status not in ("none", "known", "missing")
                    or type(example.supported) is not bool):
                raise ValueError("invalid state")
        except (ValueError, TypeError, KeyError) as error:
            raise ValueError(f"Invalid training example on line {line_number}.") from error
        examples.append(example)
    if {example.action for example in examples} != set(Action):
        raise ValueError("Training data must include all four actions.")
    return examples


def features(query: str, stage: Stage, file_status: str, supported: bool) -> tuple[str, ...]:
    return (
        "bias",
        f"stage={stage}",
        f"named={file_status}",
        f"stage={stage}|named={file_status}",
        f"stage={stage}|support={supported}",
        *(f"term={word}" for word in sorted(terms(FILE.sub("", query)))),
    )


@dataclass
class LearnedPolicy:
    weights: dict[Action, dict[str, float]]

    def probabilities(self, active: tuple[str, ...]) -> dict[Action, float]:
        scores = {action: sum(self.weights[action].get(name, 0.0) for name in active)
                  for action in Action}
        peak = max(scores.values())
        exps = {action: math.exp(score - peak) for action, score in scores.items()}
        total = sum(exps.values())
        return {action: value / total for action, value in exps.items()}

    def choose(self, state: State) -> Action:
        file_status = "known" if state.known_file else "missing" if state.explicit else "none"
        probabilities = self.probabilities(features(state.query, state.stage, file_status, state.supported))
        return max(probabilities, key=probabilities.__getitem__)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"schema": SCHEMA, "weights": self.weights},
                                   indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> LearnedPolicy:
        try:
            artifact = json.loads(path.read_text(encoding="utf-8"))
            weights = artifact["weights"]
            if artifact["schema"] != SCHEMA or set(weights) != set(Action):
                raise ValueError("unsupported schema")
            for row in weights.values():
                if not isinstance(row, dict) or any(
                    type(value) not in (int, float) or not math.isfinite(value)
                    for value in row.values()
                ):
                    raise ValueError("invalid weights")
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as error:
            raise ValueError("Invalid policy artifact. Run repo-docs train to regenerate it.") from error
        return cls({action: weights[action] for action in Action})


def train(examples: list[Example]) -> LearnedPolicy:
    policy = LearnedPolicy({action: {} for action in Action})
    samples = [(features(row.query, row.stage, row.file_status, row.supported), row.action)
               for row in examples]
    randomizer = random.Random(42)

    for _ in range(100):
        randomizer.shuffle(samples)
        for active, target in samples:
            prediction = policy.probabilities(active)
            for action, row in policy.weights.items():
                update = 0.12 * ((action == target) - prediction[action])
                for name in active:
                    row[name] = row.get(name, 0.0) + update
    return policy


def mean_loss(policy: LearnedPolicy, examples: list[Example]) -> float:
    return math.fsum(
        -math.log(policy.probabilities(features(row.query, row.stage, row.file_status, row.supported))[row.action])
        for row in examples
    ) / len(examples)
