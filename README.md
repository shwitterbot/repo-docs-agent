# Repo Docs Agent

[![CI](https://github.com/shwitterbot/repo-docs-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/shwitterbot/repo-docs-agent/actions/workflows/ci.yml)

Ask a question about a local repository and get a quote you can verify against
the source file. A policy trained from scratch chooses when to search, read,
answer, or abstain. The agent runs locally without an API key or a GPU.

```console
$ repo-docs ask --repo examples/starling --weights policy.json --trace "Which flag previews sync changes?"
Preview sync changes with `starling sync --dry-run`.
Source: README.md:9-9
  search  candidate lines: 1
  read    README.md, matching lines: 1
  answer  README.md:9-9
```

[The cited line in the demo repository](examples/starling/README.md#L9)

## Quickstart

Python 3.11 or later. Run from the repository root.

```bash
git clone https://github.com/shwitterbot/repo-docs-agent.git
cd repo-docs-agent
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
repo-docs train
repo-docs ask --repo examples/starling --weights policy.json --trace "Which flag previews sync changes?"
repo-docs evaluate
```

Point `--repo` at any local checkout. Add `--json` to `ask` for structured
evidence and the full action trace, or to `evaluate` for the per-task report.
Omit `--weights` from `ask` to run the rules baseline.

## How the agent works

```mermaid
flowchart LR
    Q["Question"] --> S["State"]
    S --> P["Policy"]
    P -->|"search / read"| I["Local line index"]
    I -->|"Candidate lines and coverage"| S
    P -->|"answer / abstain"| G["Evidence gate"]
    G --> O["Quote with citation or abstention"]
```

- [Index](src/repo_docs_agent/index.py) snapshots UTF-8 Markdown and text files
  from a local checkout and ranks individual lines by lexical overlap and
  inverse term frequency. Paths and line numbers stay attached to the text.
- [Agent](src/repo_docs_agent/agent.py) tracks the current stage and tool
  observations, rejects out-of-sequence actions, and allows a quote only when
  a read produced evidence above the lexical threshold.
- [Policy](src/repo_docs_agent/policy.py) learns weights for four actions. It
  encodes the current stage, named-file availability, evidence support and
  query words as sparse features. Training uses stochastic gradient descent
  on multiclass cross-entropy with a fixed seed. The saved JSON contains a
  schema version and the weights, which can be inspected directly.

37 labeled decisions from 18 synthetic trajectories are used for training.
The policy learns routing. Retrieval, line quoting and execution limits are
implemented in Python. See the [dataset notes](data/README.md) for the splits.

## Benchmark

20 held-out questions across two fictional repositories. Both policies use
the same index and answer gate.

| Policy | Grounded task success | First action correct | Valid citations | Mean tool calls |
| --- | ---: | ---: | ---: | ---: |
| Rules | 19/20 | 18/20 | 13/13 | 1.45 |
| Learned | 19/20 | 20/20 | 13/13 | 1.35 |

**Grounded task success** requires the expected line citation on an answerable
case or abstention on an unanswerable case. **First action accuracy** uses the
labeled first decision. **Valid citations** measure whether an emitted quote
belongs to the cited indexed line. **Tool calls** count searches and reads.

The learned policy skipped unnecessary reads on the two missing-file cases.
Both policies failed case `b10`: the question asks for an HTTP response timeout
for a batch, and lexical overlap led the agent to quote an unrelated batch-size
limit. The citation was valid, but the answer failed the task. This small
benchmark illustrates routing behavior and exposes that retrieval failure.
Real-world generalization remains unmeasured.

## Tests

```bash
python -m unittest discover -s tests -v
```

The suite covers citation line numbers, file exclusions, state transitions,
abstention, optimization, deterministic model serialization, held-out regression
checks and the train/ask/evaluate CLI flow. GitHub Actions runs on Python
3.11–3.13 and stores the benchmark report for each runtime.

## Scope

The agent returns one matching line. English keyword overlap works best for
short, single-fact questions, and queries that need semantic paraphrase or
evidence across multiple lines can miss. The index skips hidden paths, symbolic
links and common dependency directories. It caps files at 128 KB and indexes
up to 1,000 documents per run. Use a stable local checkout.
