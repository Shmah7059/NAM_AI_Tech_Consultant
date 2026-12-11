# Weakest Task 1 Answer Eval Cases (Top 5)

**PROVENANCE NOTICE (SIMULATED FIXTURE RUN):** All scores below come from offline `FixtureAnswerClient` + `simulated_rubric_judge` (`prompts/judge/v1.md`) over an isolated 14-article fixture pack plus 4 scenario articles (`900101` removed, `900102` article-injection, `900103`/`900104` contradictory sources). **These are NOT measured live Anthropic Claude results.**

Cases are ranked by mean combined score across `fast_only`, `balanced_only`, and `routed` setups.

## ans-25 (trick) — `trick`

- **Question:** Where is the built-in holographic neural search slider measured in parsecs inside General Settings?
- **Expected articles:** none
- **Mean combined score:** 0.300 | **Failed setups:** 3/3
- `balanced_only`: score `0.300`, failed — [simulated_fixture] expected=trick status=answered model=claude-sonnet-5-5 | det=0.00 rubric=0.60 (judge@v1)
- `fast_only`: score `0.300`, failed — [simulated_fixture] expected=trick status=answered model=claude-haiku-5-5 | det=0.00 rubric=0.60 (judge@v1)
- `routed`: score `0.300`, failed — [simulated_fixture] expected=trick status=answered model=claude-haiku-5-5 | det=0.00 rubric=0.60 (judge@v1)

## ans-30 (settings) — `answerable`

- **Question:** After DNS changes, how long can SSL provisioning take and what redirect is available?
- **Expected articles:** 5000665570
- **Mean combined score:** 0.533 | **Failed setups:** 2/3
- `balanced_only`: score `1.000`, passed — [simulated_fixture] kind=answerable art=1/1 terms=2/2 status=partial model=claude-sonnet-5-5 | det=1.00 rubric=1.00 (judge@v1)
- `fast_only`: score `0.300`, failed — [simulated_fixture] false_abstention kind=answerable status=unknown model=claude-haiku-5-5 | det=0.00 rubric=0.60 (judge@v1)
- `routed`: score `0.300`, failed — [simulated_fixture] false_abstention kind=answerable status=unknown model=claude-haiku-5-5 | det=0.00 rubric=0.60 (judge@v1)

## ans-31 (image_only) — `answerable`

- **Question:** Which Stripe webhook events need to remain subscribed for failed renewals and deleted subscriptions?
- **Expected articles:** 5000701001
- **Mean combined score:** 0.650 | **Failed setups:** 3/3
- `balanced_only`: score `0.650`, failed — [simulated_fixture] kind=answerable art=1/1 terms=0/2 status=answered model=claude-sonnet-5-5 | det=0.50 rubric=0.80 (judge@v1)
- `fast_only`: score `0.650`, failed — [simulated_fixture] kind=answerable art=1/1 terms=0/2 status=answered model=claude-haiku-5-5 | det=0.50 rubric=0.80 (judge@v1)
- `routed`: score `0.650`, failed — [simulated_fixture] kind=answerable art=1/1 terms=0/2 status=answered model=claude-haiku-5-5 | det=0.50 rubric=0.80 (judge@v1)

## ans-27 (settings) — `answerable`

- **Question:** Which member profile engagement metrics are recorded each month?
- **Expected articles:** 5000619186
- **Mean combined score:** 0.767 | **Failed setups:** 2/3
- `balanced_only`: score `1.000`, passed — [simulated_fixture] kind=answerable art=1/1 terms=3/3 status=answered model=claude-sonnet-5-5 | det=1.00 rubric=1.00 (judge@v1)
- `fast_only`: score `0.650`, failed — [simulated_fixture] kind=answerable art=1/1 terms=0/3 status=answered model=claude-haiku-5-5 | det=0.50 rubric=0.80 (judge@v1)
- `routed`: score `0.650`, failed — [simulated_fixture] kind=answerable art=1/1 terms=0/3 status=answered model=claude-haiku-5-5 | det=0.50 rubric=0.80 (judge@v1)

## ans-36 (multi_article) — `multi_article`

- **Question:** How do I connect a live domain for company email mailboxes and also enforce HTTPS SSL redirection?
- **Expected articles:** 5000558363, 5000665570
- **Mean combined score:** 0.825 | **Failed setups:** 3/3
- `balanced_only`: score `0.825`, failed — [simulated_fixture] kind=multi_article art=1/2 terms=2/2 status=answered model=claude-sonnet-5-5 | det=0.75 rubric=0.90 (judge@v1)
- `fast_only`: score `0.825`, failed — [simulated_fixture] kind=multi_article art=1/2 terms=2/2 status=answered model=claude-haiku-5-5 | det=0.75 rubric=0.90 (judge@v1)
- `routed`: score `0.825`, failed — [simulated_fixture] kind=multi_article art=1/2 terms=2/2 status=answered model=claude-sonnet-5-5 | det=0.75 rubric=0.90 (judge@v1)
