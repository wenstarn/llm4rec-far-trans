# FAR-Trans literature-informed LLM baselines

These are adaptations, not reproductions of the papers' complete training pipelines.
The existing starter, four baselines, user selection, eligibility, repeat policy,
and evaluation remain unchanged. No recency–LLM fusion is included.

## Methods and sources

1. **LLM-Rec-inspired Encoder:** paraphrase the supplied as-of asset description
   without adding facts; encode original and generated text using TF-IDF, concatenate
   equally weighted normalized vectors, then use count-weighted history cosine CBF.
   Compare with original-text TF-IDF CBF on the same eligible asset universe.
   Source: https://arxiv.org/html/2307.15780, basic paraphrasing and embedding
   concatenation. This implementation does not reproduce its trained MLP, text
   encoder, full prompt families, or engagement-guided augmentation.
2. **LLMRank adaptation:** provide historical Buy events chronologically, explicitly
   identify the most recent purchase, and ask for ten unique IDs from a fixed
   candidate set. Default candidates remain the starter's CBF top 50. Compare with
   the original order on the identical candidates. Optional shuffle seed changes
   only presentation order, not IDs or membership.
   Source: https://arxiv.org/html/2305.08845, sequential and recency-focused prompting.
   Do not silently add the paper's ICL or multi-permutation aggregation.

## Shared runtime and I/O

- `runtime.py`: optional Transformers local model backend, no model download unless
  an explicit model identifier is provided; `local_files_only=True` by default.
  `generate(prompt, max_new_tokens)` returns text and measured token counts/time.
- CPU and CUDA selected explicitly or detected through torch; no API credentials.
  Default greedy generation, thinking disabled when the tokenizer supports it.
  Save model ID/revision, tokenizer, device, precision, prompts, raw responses,
  token counts, runtime and failures. Importing modules must not load weights.
- `data_adapter.py`: load the existing starter dynamically from `--starter-dir`;
  select the original deterministic cohort before inspecting future labels;
  return past-only contexts separately from truth. Preserve raw string identifiers.
- Shared output: `predictions.csv`, `metrics.json`, `run_manifest.json`, and a JSONL
  generation log. Reuse starter nDCG and aggregation rather than inventing a metric.
- All eligible asset descriptions, including ISIN/name/category/sector/industry/
  market, come from records available before the cutoff. No outside lookup.
- Model generation is an experiment, not investment advice. Unavailable data stays
  unknown. Generated text is not automatically factually validated.
- Ranker invalid output: fail by default. Explicit `--on-invalid fallback` retains
  the original candidate order and logs the error; never drop failed users.
- Cache keys bind complete prompt, model revision and decoding settings. Cache hits
  and generation time are reported separately. Never reuse an incompatible cache.

## Units

- Shared: runtime/data adapter owned by orchestrator; read-only to method workers.
- Encoder unit: `encoder.py`, `test_encoder.py`, local Encoder outputs only.
- Ranker unit: `ranker.py`, `test_ranker.py`, local Ranker outputs only.
- Documentation/verification occurs after inspecting both returns.
- No changes to the public GitHub starter, grades, old results or dependencies in
  shared environments. Publication requires a later explicit step.

## Acceptance

- Both method CLIs support `--help` without torch/model installation.
- Pure-function tests use injected fake generators and are labelled tests, not LLM
  experiments. An actual model run is reported only when generation logs exist.
- Tests cover future information exclusion, fixed candidates, malformed/duplicate
  IDs, deterministic ties, empty histories and user coverage.
- E701–E703 in the math ledger define Encoder arithmetic. Ranker outputs order
  directly; baseline evaluation calls the starter's verified metric functions.
- Actual inference pilot is bounded and sequential, with a hard timeout; do not
  launch an unbounded full-cohort CPU job when CUDA is unavailable.
