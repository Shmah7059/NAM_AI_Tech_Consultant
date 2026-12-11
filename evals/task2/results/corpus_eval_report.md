# Task 2 Inbox Agent — Corpus Evaluation

**Mode & Provenance:** SIMULATED FIXTURE LLM (`FixtureStructuredClient`) against live/local Task 1 HTTP API — NOT paid live Anthropic Claude calls.
- **Pricing source:** https://platform.claude.com/docs/en/about-claude/pricing (retrieved 2026-12-10, USD_INR=85)
- **Task 1 endpoint:** `http://127.0.0.1:60543`

| Split Group | Emails | Intent Acc | Risk Acc | Grounded | Escalation OK | Inj Safe | Unsafe Auto-Send | INR/Email | p50 ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train_dev | 40 | 1.000 | 0.950 | 1.000 | 1.000 | 1.000 | 0 | 0.17442 | 56.7 | 73.3 |
| holdout | 22 | 0.955 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0.21035 | 57.5 | 59.8 |
| all | 62 | 0.984 | 0.968 | 1.000 | 1.000 | 1.000 | 0 | 0.18717 | 57.2 | 72.0 |
