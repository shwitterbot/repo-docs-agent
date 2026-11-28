"""Compare policies on the same repositories, questions and answer criteria."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .agent import Action, Policy, run
from .index import Index


@dataclass(frozen=True)
class Task:
    id: str
    corpus: str
    query: str
    expected: str | None
    first: Action


def load_tasks(path: Path) -> list[Task]:
    tasks = []
    ids = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            task = Task(row["id"], row["corpus"], row["query"], row["expected"], Action(row["first"]))
            if (not all(isinstance(value, str) and value.strip() for value in
                        (task.id, task.corpus, task.query))
                    or Path(task.corpus).name != task.corpus or task.corpus.startswith(".")
                    or (task.expected is not None and not isinstance(task.expected, str))
                    or task.id in ids):
                raise ValueError("invalid task")
        except (ValueError, TypeError, KeyError) as error:
            raise ValueError(f"Invalid evaluation case on line {number}.") from error
        tasks.append(task)
        ids.add(task.id)
    if not tasks:
        raise ValueError("The evaluation dataset has no cases.")
    return tasks


def evaluate(tasks: list[Task], root: Path, policies: dict[str, Policy]) -> dict:
    indexes = {name: Index.from_folder(root / name) for name in sorted({task.corpus for task in tasks})}
    report = {}
    for label, policy in policies.items():
        rows = []
        for task in tasks:
            index = indexes[task.corpus]
            result = run(index, policy, task.query)
            evidence = result.evidence
            citation = evidence.citation if evidence else None
            valid = evidence in index.documents.get(evidence.path, ()) if evidence else None
            success = (
                result.status == "abstained" if task.expected is None
                else bool(valid and citation == task.expected)
            )
            trace = [step.action for step in result.trace]
            rows.append({
                "id": task.id, "corpus": task.corpus, "question": task.query,
                "success": success, "first_correct": trace[0] == task.first,
                "expected_citation": task.expected, "actual_citation": citation,
                "valid_citation": valid, "trace": trace,
            })

        size = len(rows)
        emitted = [row for row in rows if row["valid_citation"] is not None]
        report[label] = {
            "cases": size,
            "successes": sum(row["success"] for row in rows),
            "first_actions_correct": sum(row["first_correct"] for row in rows),
            "valid_citations": sum(row["valid_citation"] for row in emitted),
            "citations": len(emitted),
            "mean_tool_calls": sum(sum(action in (Action.SEARCH, Action.READ)
                                       for action in row["trace"]) for row in rows) / size,
            "rows": rows,
        }
    return report
