# Task 1 Answer Routing Benchmark Comparison

**Status: SIMULATED FIXTURE BENCHMARK** — ran `FixtureAnswerClient` + `simulated_rubric_judge` (`prompts/judge/v1.md`) over the 14-article fixture pack plus 4 scenario articles (`900101` removed, `900102` article injection, `900103`/`900104` conflicting retention policies). **These are NOT live Claude results.**

- **Entry point:** `kb eval` (or `python -m app.answer.eval_answer`)
- **Cases evaluated:** 40 per setup (120 `EvalResult` rows)
- **Category coverage:** article_injection: 1, contradictory_sources: 1, extra_mile: 1, how_to: 6, image_only: 6, multi_article: 2, question_injection: 3, refunds_cancellations: 1, removed_article: 1, settings: 6, trick: 4, unanswerable: 8

| Setup | Mode | Det check | Rubric judge | Combined quality | Grounded | Answer hit | IDK-P | IDK-R | INR / ans | Total INR | p50 ms | p95 ms | Fast / bal |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fast_only | SIMULATED fixture | 0.875 | 0.950 | 0.912 | 1.000 | 0.750 | 0.938 | 0.938 | 0.01923 | 0.76909 | 53.9 | 56.9 | 40 / 0 |
| balanced_only | SIMULATED fixture | 0.938 | 0.975 | 0.956 | 1.000 | 0.917 | 1.000 | 0.938 | 0.40558 | 16.22327 | 54.1 | 63.9 | 0 / 40 |
| routed | SIMULATED fixture | 0.900 | 0.960 | 0.930 | 1.000 | 0.833 | 0.938 | 0.938 | 0.17402 | 6.96071 | 53.5 | 57.4 | 23 / 17 |
