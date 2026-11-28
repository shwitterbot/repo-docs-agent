# Data

- `train.jsonl` contains 37 labeled decision states across 18 synthetic
  trajectories. The labels describe whether the agent should search, read,
  quote an answer, or abstain. Each row represents what the policy sees at one
  step, including the stage, named-file availability and evidence support.
- `holdout.jsonl` contains 20 end-to-end tasks over two small, fictional example
  repositories. A case specifies its first action and expected line citation,
  or a null citation when the agent should abstain. Training never reads this
  file or the example repositories.
- These are hand-built fixtures for a small benchmark. They test the mechanics
  of routing and retrieval and contain deliberate near misses. They do not
  measure generalization to real repositories.
