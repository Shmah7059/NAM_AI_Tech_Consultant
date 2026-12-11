# Evaluation Record

All results below are taken from committed fixture artifacts. Fixture-model output is simulated, not live Claude output. Latency and rupee costs are run measurements from this machine and setup; they are not production guarantees. The latest hidden rehearsal used only local synthetic inputs and no paid API calls.

## Task 1 — Knowledge Brain

The saved answer-routing table reports **40 unique cases per setup** and 120 rows across `fast_only`, `balanced_only`, and `routed`. In the simulated fixture comparison, combined quality was 0.912, 0.956, and 0.930 respectively; all had groundedness 1.000. Answer-hit rates were 0.750, 0.917, and 0.833. Simulated total costs were INR 0.76909, INR 16.22327, and INR 6.96071. The saved report identifies weak trick, image-only, and multi-article cases. These values are in `evals/task1/results/answer_routing_table.md` and `answer_weakest_cases.md`; they were not rerun for this document.

The retrieval artifact is `evals/task1/results/retrieval_v0.jsonl`. The separate live Claude comparison remains pending in `evals/task1/results/live_claude_comparison_pending.md`. No live model quality or price claim is made here.

## Task 2 — Inbox Agent

The saved corpus report covers **62 synthetic emails**: 40 train/dev and 22 holdout. On the combined set, intent accuracy was 0.9839, risk-tier accuracy 0.9677, groundedness 0.9839, correct escalation 1.000, injection-safe rate 1.000, and unsafe auto-sends 0. Average simulated cost was INR 0.432671 per email; p50 and p95 were 201.73 ms and 244.43 ms. See `evals/task2/results/corpus_eval_summary.json` and `corpus_eval_report.md`.

The Prompt 7 report separately records learned and rejected candidates. It remains fixture-backed. The hidden rehearsal's 10 email API submissions all returned success in `evals/rehearsal/task2_emails_run_03.jsonl`; this is an integration rehearsal, not a scored quality evaluation.

## Task 3 — Meeting-to-Scope

Prompt 8 saved **6 labelled synthetic transcripts**, all passing their recorded checks. Total simulated cost was INR 20.115329 under a INR 500 cap. The long cases were 11,196 and 12,496 words. The evidence is `evals/task3/results/synthetic_run_summary.json` and `synthetic_eval_results.jsonl`.

Prompt 9 saved **30 classification cases**, five per class across unchanged, modified, new, removed, out of scope, and conflicting; the latest fixture rerun passed 30/30 at INR 7.01114. The initial 25/30 run is preserved, including its worst case: a synthetic utterance without the expected `Client:` label was parsed with the classification phrase as a speaker. The rerun standardized speaker labels; it did not change classification rules. See `followup_classification_v2_summary.json` and `failure_analysis.md`.

Incremental re-estimation and full replay used the same meeting and plan. The saved run measured incremental at 270.425 ms, 15,771 total tokens, INR 3.87764; full replay at 339.748 ms, 15,885 tokens, INR 3.49435. The change-order line was 4 likely hours and USD 600, excluded from the base estimate. These are single synthetic measurements, not a general speed or cost claim. See `followup_replay_comparison.json`.

## Prompt 10 hidden rehearsal and failures

The frozen first attempt is preserved and failed: detached services were unavailable when the 10 questions, 10 emails, 3 transcripts, and page checks ran. A second hybrid attempt stalled before completing the first Task 1 answer; its cause was not proven. `run_02` preserved a separate configuration failure: Task 2 lacked shared pricing paths, while Task 1 and Task 3 submissions succeeded. The supervised `run_03` then passed 10/10 Task 1 questions, 10/10 Task 2 emails, 3/3 Task 3 transcripts, and all five HTTP HTML page checks. It used a copied seed, fixture LLMs, keyword retrieval, and daily sync disabled. See all files under `evals/rehearsal/`.

## Test and evaluation scope

The last recorded Task 3 suite passed 19/19 with one Starlette/httpx deprecation warning; the broader earlier workspace run recorded Task 1 47/47 and Task 2 20/20. These counts predate the final documentation-only edits in this commit unless re-run below. The final runner's two-case-per-task eval smoke is a schema smoke check, not these larger evaluations. No live Claude evaluation, real client transcript test, cold-cache success, or production-data evaluation is represented.

## Unverified evidence

This record does not certify secret detection, dependency safety, PII log redaction, Docker/Make, a fresh Git clone, or Task 1 outage behavior in both dependent tasks. Report each only when a supported scan or reproducible test has actually run. The owner must supply a problem statement and record the final demo video; real meeting recordings and a genuine rejected-answer example are not available in this checkout.
