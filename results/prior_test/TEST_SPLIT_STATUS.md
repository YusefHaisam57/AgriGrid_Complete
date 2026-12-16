# Held-out test split status — already accessed

**Do not run another test evaluation.** The supplied archives already contain prior test-split access on December 6, 2026. At minimum, the following artifacts exist:

- REINFORCE `reinforce_extended`, training seed 0: 360 test rows in `reinforce/reinforce_extended_s0_existing_test.jsonl`.
- Q-learning `q_plain_A`: 1,800 test rows in `q_learning/q_plain_A_existing_test.jsonl`.
- Q-learning `q_plain_M_macro`: 1,800 test rows in `q_learning/q_plain_M_macro_existing_test.jsonl`.

Original access logs are preserved in the same folders. These results have not been merged into validation summaries or the website dashboard. No additional test split was evaluated during this consolidation.

Since the held-out test has already been observed, another run would not be an independent final test. The guards in `eval.py` and `scripts/run_final_test.py` deliberately refuse test-split execution while this marker exists. Do not delete this marker to bypass the restriction.
