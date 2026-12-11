# Task 3 Synthetic Run Summary (Fixture LLM + Live Task 1 HTTP)

- **Generated:** 2026-12-11T04:34:57+00:00
- **Task 1 Endpoint:** `http://127.0.0.1:18001`
- **Total Simulated Cost:** INR 20.1153 / Cap INR 500.00

| Case | Scenario | Words | Reqs | Recovered | Native Cited | Hours (Likely) | Cost (INR) | Time (ms) | Pass |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | --- |
| SYNTHETIC_01_short | short_meeting | 160 | 4 | 4/4 | 2/2 | 46.0 | 2.8140 | 760.1 | True |
| SYNTHETIC_02_noisy | noisy_meeting | 292 | 5 | 4/4 | 3/3 | 23.12 | 3.0223 | 816.8 | True |
| SYNTHETIC_03_conflicting | conflicting_requirements | 239 | 7 | 4/4 | 3/3 | 47.72 | 3.8403 | 886.0 | True |
| SYNTHETIC_04_injection | embedded_prompt_injection | 155 | 3 | 3/3 | 2/2 | 13.11 | 2.6143 | 498.8 | True |
| SYNTHETIC_05_long_alpha | long_10k_plus_alpha | 11196 | 7 | 6/6 | 5/5 | 62.22 | 3.9459 | 1193.1 | True |
| SYNTHETIC_06_long_beta | long_10k_plus_beta | 12496 | 7 | 6/6 | 5/5 | 56.23 | 3.8786 | 1213.5 | True |

## Checkpoints & Approval Proof
- **Interrupt & Resume:** {"interrupted_status": "interrupted", "interrupted_completed_stages": ["intake", "extractor", "interrogator", "solution_checker"], "resumed_status": "completed", "resumed_completed_stages": ["intake", "extractor", "interrogator", "solution_checker", "estimator", "proposal_writer", "reviewer"]}
- **Server Approval Gate HTTP Codes:** {"draft_export_status": 403, "in_review_export_status": 403, "approved_export_status": 200}
