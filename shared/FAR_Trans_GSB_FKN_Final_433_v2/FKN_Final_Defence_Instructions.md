# FKN Final Project and Defence Instructions

**Team submission deadline:** Monday, 14 December 2026, 23:59 Moscow time (MSK). This is the final **team project submission**, not another individual homework. Use your Session 3 experiments and draft as a starting point.

**Official evaluation package:** Use `FAR_Trans_GSB_FKN_Final_433_v2.zip`. It adds verified reference predictions and scores for the same official 433 users. The user list, prediction cutoff, evaluation window, and submission deadline are unchanged from the first 433-user ZIP. Do not use the earlier 500-user package.

## 1. What your team submits

Submit one final version per team:

1. **Short paper (PDF).** State the research question, the closest prior work, your method and what it changes, the main comparison and ablation, the results, a failure case, and the limitations. Distinguish development results from results on the official evaluation set. Name each member's concrete contribution and point to evidence for it.
2. **Reproducible code.** Use the team repository already registered for the project. Identify the exact commit and provide a README with the model and version, dependencies, configuration, and command needed to produce your final predictions. Ensure the instructor has access. Include the settings used, your fallback policy if applicable, and the number of invalid outputs and fallbacks. Do not include credentials.
3. **Official predictions (`predictions.csv`).** Submit exactly one final method for the team. Use the header `method,user_id,rank,ISIN` and the same method name on all rows. Include exactly 10 distinct eligible ISINs per official user, with ranks 1 through 10: 4,330 data rows for 433 users. Keep IDs as strings. Validate the file with the evaluator below before submitting. If you generated predictions for the earlier 500-user list, rerun your final configuration on the new `users.txt`; do not submit the old file or only the overlapping users.

The final hand-in location and the defence booking form will be communicated in the FKN course chat. The existing individual homework requirements are unchanged.

## 2. Official FKN evaluation

| Setting | Rule |
|---|---|
| Users | The 433 IDs in `users.txt`, shared with GSB. Use the entire list as supplied. The selection required an eligible buy from 1 June through 31 August 2021 and buys of at least three distinct eligible assets in the evaluation window. The three-month selection rule does not restrict the history a method may use. |
| Prediction cutoff | 1 September 2021. Inputs, features and training labels must have been available **strictly before** the cutoff. |
| Evaluation window | From 1 September 2021 inclusive to 31 October 2021 exclusive (60 days). Targets are eligible assets the user actually bought in this window. |
| Eligible assets | 785 assets with metadata and at least one positive closing price before the cutoff. Use as-of metadata; do not use future rows. |
| Transaction rules | Exclude exact duplicate rows and reconstructed initial positions (negative transaction IDs). Repeat purchases are valid targets. |
| Candidate generation | You may choose how to generate your own candidates from the shared eligible universe. For a reranking-only comparison, keep the candidates and initial order identical across the compared conditions. |
| Primary metric | Unrounded mean nDCG@10 across all 433 users. Rankings are computed separately within FKN and GSB. |

Use development data to choose and tune your method. The official list was selected using evaluation-period purchase counts, so this is a buyer-conditioned benchmark, not a hidden test or a representative sample of all users. Do not inspect per-user evaluation purchases to choose variants or tune to official scores. The ZIP includes reference recommendations, not a copy of the dataset, per-user answer labels, or per-user scores.

## 3. Run the package

Extract the ZIP and run these commands from its top-level folder. Download `FAR-Trans.zip` from the [University of Glasgow dataset page](https://researchdata.gla.ac.uk/1658/), extract it, and replace `/path/to/FAR-Trans` with the folder containing `transactions.csv`, `asset_information.csv`, `customer_information.csv`, and `close_prices.csv`. Python 3.10+ and the standard library are sufficient for the classical methods and evaluator. The evaluator checks the dataset and official user-list SHA-256 values in `protocol.json`.

**Score the bundled references without running any models.** `reference_metrics/predictions.csv` contains Top-10 recommendations for six methods on the same 433 users. `reference_metrics/result.json` contains the full-precision aggregate scores and the Encoder revision.

| Reference method (`--method`) | Mean nDCG@10 |
|---|---:|
| Popularity (`popularity`) | 0.216381 |
| CBF (`cbf`) | 0.191892 |
| Latest Buy (`latest_buy`) | 0.501732 |
| Latest Buy or Sell (`latest_buy_or_sell`) | 0.487530 |
| Original-text TF-IDF CBF (`original_text_cbf`) | 0.349868 |
| Qwen3-1.7B Encoder (`llmrec_encoder`) | 0.353697 |

```bash
python3 fkn_final_evaluate.py --data-dir /path/to/FAR-Trans \
  --predictions reference_metrics/predictions.csv --method llmrec_encoder
```

Choose a different `--method` to score another reference. Do not submit this multi-method reference file as your team's output.

**Regenerate the four classical predictions (optional):**

```bash
python3 far_trans_starter/starter.py run --data-dir /path/to/FAR-Trans \
  --output-dir outputs/classical --users-file users.txt \
  --cutoff 2021-09-01 --horizon-days 60 --cohort warm --candidate-count 50
```

**Validate and score your team's final file:**

```bash
python3 fkn_final_evaluate.py --data-dir /path/to/FAR-Trans \
  --predictions predictions.csv
```

For a local multi-method file, you can add `--method latest_buy` (or another method name) to inspect a single method. The official prediction file itself must contain only one method. The starter commands write their own run metadata; use the package's `protocol.json` as the authoritative specification, not the starter's defaults.

**Regenerate the Encoder predictions (optional):** The Encoder ranks the full eligible universe using a buy-count-weighted TF-IDF profile over original asset metadata and its Qwen paraphrases. Its matched no-LLM control uses only the original metadata. Local generation requires a hardware-compatible PyTorch and Transformers environment and a cached model or local model directory. No model is downloaded by default. See `far_trans_llm_baselines/requirements-optional.txt` and `far_trans_llm_baselines/CONTRACT.md`.

```bash
python3 far_trans_llm_baselines/encoder.py --data-dir /path/to/FAR-Trans \
  --output-dir outputs/encoder --users-file users.txt \
  --cutoff 2021-09-01 --horizon-days 60 --candidate-count 50 \
  --model Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
  --device auto --on-invalid fallback
```

**Optional Ranker example:** `far_trans_llm_baselines/ranker.py` prompts the model to reorder the starter's 50 CBF candidates. Use the Encoder command with `ranker.py` and a separate output directory to try it. With `--on-invalid fallback`, invalid outputs retain the original top ten and are logged. There is no verified Ranker score for the official 433 users; the Ranker is not a required reference.

## 4. Defence and assessment

The defence is on **Tuesday, 15 December 2026**. Each team has **10 minutes total, including questions**. Book one slot for the team. Your team only needs to attend during its booked slot. The booking instructions will be shared separately. Not every team member needs to present, but the presenting members must be able to defend the whole project. If the presenters cannot cover a part, the member responsible for that part should be available for questions during the slot.

Be ready to explain what you tested and why, which comparison directly answers the question, what the main results and one failure case show, how to reproduce the result, and what each member contributed. A fair comparison and a well-supported conclusion matter even if the method does not beat a baseline.

**C1 — Research question and logic of the comparison.** State a specific research question that is distinct from what prior work has already established. Your main experiment must directly answer that question. For example, if you keep the candidate list fixed and only change the order, you can assess the effect of the Ranker, but you cannot support a claim that the Encoder selected better candidates.

Report all four classical baselines; you may use the bundled results. For Encoder work, compare with the bundled Encoder and use original-text TF-IDF as the matched control for the effect of its rewrite, or the corresponding no-rewrite control for a different setup. For reranking work, compare with the unchanged order of your exact same candidates. If you use the starter's default CBF candidates, `cbf` is that control; otherwise score the first ten in your own initial order. For hybrid work, use the comparisons that isolate the contributions you claim. These comparisons are assessed under C1; using a supplied model as your final method or beating a reference is not required. State which comparator your claimed improvement is against and use official nDCG@10 under matched conditions. Report negative or inconclusive results as such.

The announced assessment remains **30 points** for correctness, evidence, reproducibility and defence; **20 points** for the course's Stanford AI review component; and **50 points** for the common benchmark ranking within FKN. The benchmark evaluates the team's final submission, not each student's method separately. Individual contributions are assessed separately. The official unrounded score determines benchmark order; for equal scores, the announced tie-break is shorter end-to-end recommendation-generation time under common conditions, then average rank if both are tied. Report training time separately and state how preprocessing and caching were handled. Common timing details will be communicated separately.
