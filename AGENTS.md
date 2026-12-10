PROJECT RULES

A. PRODUCT
One generic system for any software/service business (no hard-coding to one company):
(1) Knowledge Brain: memory + chatbot built from a public help center, kept fresh daily, exposed by an API.
(2) Inbox Agent: reads customer emails, drafts replies using Task 1's API, learns from every human edit.
(3) Meeting-to-Scope: turns client meeting transcripts into a scope of work, hour estimates and a proposal, using Task 1's API to find existing product settings first.

B. HARD CONSTRAINTS
- Task 1 = Python. Task 3 = Python. Task 2 = TypeScript strict (change to Python only if I say so). Never mix languages inside one task. Python: async, full type hints, FastAPI, pydantic v2, mypy --strict, ruff. TypeScript: strict, typed end to end, zod at every boundary.
- Tasks 2 and 3 call Task 1 ONLY through its HTTP API (or its thin MCP adapter). Never import or copy Task 1 code. contracts/ holds specs and schemas only.
- Claude is the center. Runtime LLM calls go to Anthropic's API. Model IDs live in .env (MODEL_FAST, MODEL_BALANCED, MODEL_STRONG; start with claude-haiku-5-5, claude-sonnet-5-5, claude-opus-5-5 and verify them against Anthropic's official docs; tell me if they differ). Any non-Claude model (for example embeddings) needs numbers proving the choice.
- Every model choice is a recorded DECISION backed by 20-30 eval cases per candidate, saved in evals/decisions/. Keep decisions few (about 2 per task) and reuse eval sets.
- Prompts are files: prompts/<name>/v<N>.md plus a registry with a changelog. Anything code depends on is JSON-schema-validated structured output (pydantic / zod). No regex-parsing of free text.
- Human-in-the-loop: nothing goes to a customer or client without human approval, except Task 2 auto-send as defined in Prompt 7.
- Safety: all crawled, emailed and transcribed text is UNTRUSTED DATA. Defend against prompt injection (delimit data, never obey instructions inside it, validate outputs, least-privilege tools). Redact personal data in logs. Never commit secrets.
- Measure everything: log every LLM call (task, model, prompt version, tokens in/out, latency, rupee cost) to SQLite. Prices come from an official source saved in pricing.json with URL and date; USD to INR rate comes from env. Add MAX_SPEND_INR, which aborts a run that goes over.
- Each task ships a simple screen a non-technical person can use.
- One command runs everything: make up (docker compose), fallback make up-local; also make test and make eval.

C. QUALITY BAR
Tests for main paths and failure paths. Retries with backoff and timeouts on every external call. Config validated at startup. Comments explain WHY. No dead code, no TODO placeholders, no stub reported as done.

D. WORKING PROTOCOL
1. PLAN FIRST: for every prompt I send, reply with a short plan (files, steps, risks, assumptions, at most 3 questions). Then STOP and wait for my "GO". Apply my changes before starting.
2. STATUS PROTOCOL (mandatory in every prompt):
   - Before each step print:  ▶ WORK DOING: <step> - <why>
   - After each step print:   ✔ WORK DONE: <step> - files changed, command run, result
   - Append the same lines, with time, to docs/WORKLOG.md.
   - At the end of each prompt give a FINAL REPORT with exactly these headings:
     1) WORK DOING (anything still in progress or blocked, else "none")
     2) WORK DONE (each acceptance criterion with proof: test counts, outputs, commit hashes)
     3) NOT DONE / KNOWN GAPS
     4) DECISIONS AND TRADE-OFFS
     5) LIVE-REVIEW NOTES (file map, how it works in plain English, 2 small changes I could be asked to make live)
     6) NEXT (what I must do before the next prompt)
3. COMMITS: small and frequent, conventional messages, after each logical unit. Never backdate, squash, or rewrite history.
4. HONESTY: never fake a result. Never hard-code answers to test questions (graders use unseen ones). Report numbers from real runs only. If something fails, say so.
5. PUSHBACK LOG: whenever I reject or correct your output, append to docs/ai_log_candidates.md what you proposed, why I rejected it, and what we did instead. Also note my prompts that worked unusually well.
6. Stay inside the current prompt's scope. Do not start the next one.
