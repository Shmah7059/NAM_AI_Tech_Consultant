# Task 3 follow-up failure analysis

The 30-case rerun passed 30 cases (accuracy 1.0). Inputs were labelled synthetic and outputs came from FixtureScopeClient. The initial run is retained in followup_classification_initial.jsonl.

Current class counts: `{"conflicting": 5, "modified": 5, "new": 5, "out of scope": 5, "removed": 5, "unchanged": 5}`.
The current run has no failing case.

Preserved initial run: 25/30 passed (0.8333); its worst failure was `{"id": "extra-1", "expected": "out of scope", "text": "Extra request outside scope: add a separate module 1", "run_id": "synthetic-eval-extra-1", "actual": "new", "passed": false, "elapsed_ms": 14.881, "tokens_in": 759, "tokens_out": 120, "cost_inr": 0.23103}`.
Cause: the synthetic utterance began with `Extra request outside scope:` instead of a recognized `Client:` speaker label. Intake parsed the leading phrase as the speaker and left `add a separate module` as the utterance, so the out-of-scope cue was lost. The rerun standardized speaker labels; it did not change the six classification rules.
