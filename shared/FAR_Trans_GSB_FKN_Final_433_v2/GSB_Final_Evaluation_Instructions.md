# GSB Final Project: Official FAR-Trans Evaluation

Use `FAR_Trans_GSB_FKN_Final_433_v2.zip` for the final benchmark. It adds verified reference predictions and scores without changing the protocol or the 433-user list. GSB and FKN share the evaluation rules, but team standings are computed separately. This does not change GSB's submission deadline, defence schedule, or assessment rules. AVITO uses its own package.

- **Prediction cutoff:** 1 September 2021. Inputs, features, and training labels must be available strictly before the cutoff.
- **Evaluation:** 1 September through 30 October 2021 inclusive (60 days). Relevant items are distinct eligible assets bought during this window. Repeat buys count; exact duplicate rows and negative transaction IDs are excluded.
- **Official users:** Use all 433 IDs in `users.txt`. Each had an eligible buy from 1 June through 31 August 2021 and bought at least three distinct eligible assets in the evaluation window. This is a buyer-conditioned selection rule, not a requirement to train on exactly three months. Do not inspect individual evaluation purchases to tune your method.
- **Submission:** One final method in `predictions.csv`, header `method,user_id,rank,ISIN`, exactly 10 distinct eligible assets per user at ranks 1 through 10 (4,330 data rows).
- **Ranking metric:** Unrounded mean nDCG@10 across all 433 users. Compare methods on the same list; scores from another list do not apply.

See the shared [evaluation rules](FKN_Final_Defence_Instructions.md#2-official-fkn-evaluation) and [package commands](FKN_Final_Defence_Instructions.md#3-run-the-package). The packaged `fkn_final_evaluate.py` validates and scores submissions for both cohorts; use the GSB course instructions for all other requirements.
