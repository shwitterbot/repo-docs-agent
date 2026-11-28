"""Command-line entry points for asking, training and evaluating."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict
from pathlib import Path

from .agent import RulesPolicy, run
from .evaluation import evaluate, load_tasks
from .index import Index
from .policy import LearnedPolicy, load_examples, mean_loss, train

CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description="Ask questions about local repository documentation.")
    commands = cli.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask", help="answer using local documentation")
    ask.add_argument("question")
    ask.add_argument("--repo", type=Path, default=Path("."))
    ask.add_argument("--weights", type=Path, help="use a trained policy instead of rules")
    ask.add_argument("--trace", action="store_true", help="show the agent's action sequence")
    ask.add_argument("--json", action="store_true", help="emit JSON, including the trace")

    fit = commands.add_parser("train", help="train and save a softmax policy")
    fit.add_argument("--data", type=Path, default=Path("data/train.jsonl"))
    fit.add_argument("--output", type=Path, default=Path("policy.json"))

    benchmark = commands.add_parser("evaluate", help="compare rules with trained weights")
    benchmark.add_argument("--weights", type=Path, default=Path("policy.json"))
    benchmark.add_argument("--cases", type=Path, default=Path("data/holdout.jsonl"))
    benchmark.add_argument("--corpora", type=Path, default=Path("examples"))
    benchmark.add_argument("--json", action="store_true", help="emit JSON with per-task traces")
    return cli


def main(argv: list[str] | None = None) -> int:
    cli = parser()
    args = cli.parse_args(argv)
    try:
        if args.command == "train":
            examples = load_examples(args.data)
            policy = train(examples)
            policy.save(args.output)
            print(f"Trained on {len(examples)} decisions. Mean training loss: {mean_loss(policy, examples):.4f}.")
            print(f"Saved weights to {args.output}.")
            return 0

        policy = LearnedPolicy.load(args.weights) if args.weights else RulesPolicy()
        if args.command == "evaluate":
            report = evaluate(load_tasks(args.cases), args.corpora, {"rules": RulesPolicy(), "learned": policy})
            if args.json:
                print(json.dumps(report, indent=2, ensure_ascii=True))
            else:
                for name, row in report.items():
                    print(f"{name:7}  success {row['successes']}/{row['cases']}  "
                          f"first action {row['first_actions_correct']}/{row['cases']}  "
                          f"valid citations {row['valid_citations']}/{row['citations']}  "
                          f"mean tool calls {row['mean_tool_calls']:.2f}")
            return 0

        if not args.question.strip():
            cli.error("The question must contain text.")
        result = run(Index.from_folder(args.repo), policy, args.question)
        if args.json:
            output = asdict(result)
            if result.evidence:
                output["evidence"]["citation"] = result.evidence.citation
            print(json.dumps(output, indent=2, ensure_ascii=True))
        else:
            if result.evidence:
                print(CONTROL.sub("", result.evidence.text))
                print(f"Source: {CONTROL.sub('', result.evidence.citation)}")
            else:
                print(result.reason)
            if args.trace:
                for step in result.trace:
                    print(f"  {step.action:7} {CONTROL.sub('', step.observation)}")
        return 0
    except (OSError, ValueError) as error:
        cli.error(CONTROL.sub("", str(error)))


if __name__ == "__main__":
    raise SystemExit(main())
