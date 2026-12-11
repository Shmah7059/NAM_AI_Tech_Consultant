# Task 2 Prompt 7 — Learning, Promotion, Rollback & Model Evaluation

**Mode & Provenance:** SIMULATED FIXTURE LLM (`FixtureStructuredClient`) against live/local Task 1 HTTP API — paid live Anthropic Claude calls remain pending.
- **Pricing source:** https://platform.claude.com/docs/en/about-claude/pricing (retrieved 2026-12-10, USD_INR=85)
- **15 Train Edits Simulated:** analyses=15, active_lessons=3, candidate_lessons=0, few_shot_examples=15

## Promotion Gate & One-Click Rollback (22 Locked Holdout Emails)
| Candidate | Gate Outcome | Quality | Edit Dist | Grounded | Escalation OK | Unsafe Auto | INR/Email | p50 ms | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (v1) | reference | 0.643 | 0.748 | 1.000 | 1.000 | 0 | 0.50222 | 190.6 | 221.7 |
| v2-learned-3lessons | **promoted** -> rolled_back (rolled_back) | 0.654 | 0.676 | 1.000 | 1.000 | 0 | 0.47126 | 186.4 | 217.6 |
| v2-bloated-regression-test | **rejected** | 0.327 | 0.823 | 1.000 | 1.000 | 0 | 0.51648 | 198.8 | 240.5 |

## Corpus Metrics with Learned v2 (40 Train/Dev + 22 Holdout)
| Split | Emails | Intent Acc | Risk Acc | Grounded | Action OK | Unsafe Auto | INR/Email | p50 ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train_dev | 40 | 1.000 | 0.950 | 1.000 | 1.000 | 0 | 0.37500 | 202.5 | 259.5 |
| holdout | 22 | 0.955 | 1.000 | 1.000 | 1.000 | 0 | 0.47126 | 186.4 | 217.6 |

## Classifier Model Comparison (30 Non-Train Emails)
| Model | Intent Acc | Risk Acc | Injection Recall | INR/Email | p50 ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| claude-haiku-5-5 | 0.967 | 1.000 | 1.000 | 0.00740 | 4.0 | 5.7 |
| claude-sonnet-5-5 | 0.967 | 1.000 | 1.000 | 0.14804 | 3.4 | 4.8 |

## Drafter Model Comparison (30 Non-Train Emails)
| Candidate | Quality | Edit Dist | Grounded | Unsafe Auto | INR/Email | p50 ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| claude-haiku-5-5 | 0.659 | 0.661 | 1.000 | 0 | 0.06415 | 197.9 | 245.9 |
| claude-sonnet-5-5 | 0.659 | 0.661 | 1.000 | 0 | 1.28296 | 191.7 | 249.5 |
| routed(haiku_low_risk+sonnet_sensitive) | 0.659 | 0.661 | 1.000 | 0 | 0.43879 | 197.6 | 229.9 |
