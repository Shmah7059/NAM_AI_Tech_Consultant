# Evaluation record

All figures below come from saved result files or recorded test runs. Fixture and live model measurements are kept separate. No live Claude evaluation is represented here.

## Task 1

The saved retrieval set has 25 unique fixture questions and 250 result rows across 10 configurations. The saved answer-routing set has 35 unique fixture questions and 105 rows across three configurations. The results are simulated and were recorded before the current Prompt 9/10 run. They were not rerun today. Review `evals/task1/results/answer_routing_table.md` and `answer_weakest_cases.md` for configuration summaries and the weakest recorded case. No current live candidate comparison is available.

## Task 2

The repository test suite includes an evaluation over 62 synthetic corpus emails, with train/dev and holdout reported separately and zero unsafe auto-sends in that recorded run. The workspace smoke runner processed two fixture cases at zero cost today. The 20 Task 2 tests passed in the full run. This is fixture evidence, not live inbox evidence.

## Task 3

The saved Prompt 8 result file contains six labelled synthetic transcripts. All six passed the recorded checks, with simulated cost INR 20.1153 under a INR 500 cap. The two long cases contained 11,196 and 12,496 words. The saved summary records per-run time between 498.8 and 1,213.5 ms, with 6/6 selected requirements recovered on the long cases. The current full Task 3 suite has 19 passing tests, including the new synthetic follow-up and approved document read-back test. This does not meet the requested 25 distinct Task 3 eval cases. No measured two-model comparison or one-week throughput comparison is recorded.

## Current checks and failures

Today’s workspace eval smoke processed two cases per task. Task 1 tests passed 47/47, Task 2 tests passed 20/20, and Task 3 tests passed 19/19. Task 3 pytest reported one Starlette/httpx deprecation warning. The first startup attempt failed because FastEmbed looked in an empty temporary cache and could not resolve Hugging Face. Setting `TEMP` and `TMP` to `data/tmp` used the warmed cache and the subsequent startup passed. A separate cold-cache failure must be addressed before clean-machine setup is considered reproducible.
