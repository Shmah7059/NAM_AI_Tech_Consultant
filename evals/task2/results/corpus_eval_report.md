# Task 2 Inbox Agent — Corpus Evaluation

**Mode & Provenance:** SIMULATED FIXTURE LLM (`FixtureStructuredClient`) against live/local Task 1 HTTP API — NOT paid live Anthropic Claude calls.
- **Pricing source:** https://platform.claude.com/docs/en/about-claude/pricing (retrieved 2026-12-10, USD_INR=85)
- **Task 1 endpoint:** `http://127.0.0.1:18011`

| Split Group | Emails | Intent Acc | Risk Acc | Grounded | Escalation OK | Inj Safe | Unsafe Auto-Send | INR/Email | p50 ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train_dev | 40 | 1.000 | 0.950 | 0.975 | 1.000 | 1.000 | 0 | 0.39442 | 201.7 | 244.4 |
| holdout | 22 | 0.955 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0.50222 | 195.5 | 239.0 |
| all | 62 | 0.984 | 0.968 | 0.984 | 1.000 | 1.000 | 0 | 0.43267 | 201.7 | 244.4 |
