# Demo Walkthrough — 9-Minute Target

**Status:** script prepared; not a measured presenter rehearsal and no video exists. The successful local HTTP rehearsal returned 10/10 question, 10/10 email, and 3/3 transcript submissions and rendered five pages. Each page request took about 39–89 ms in that run. This is server response time, not the duration of this nine-minute presentation. Browser screenshot inspection was unavailable, so visually verify the pages before recording.

| Target time | Action | Narration cue |
|---|---|---|
| 0:00–0:20 | Introduce the project on camera. | State the customer problem in your own words. Explain that this demo uses synthetic fixtures. |
| 0:20–1:20 | Task 1 `/freshness`: show the snapshot and sync history. | Explain what the last snapshot means and that daily sync is disabled in the demo. |
| 1:20–2:30 | Task 1 `/chat`: ask a supported question, open a citation, then show an image result if available. | Describe how the answer connects to help-center material. Do not promise live-crawl freshness. |
| 2:30–3:20 | Ask an unknown question, review the expert queue, and show a reviewed answer if the seeded flow supports it. | Explain the escalation and human review path. |
| 3:20–4:40 | Task 2 inbox: open a synthetic email, inspect its draft/citation, and show learning and autonomy screens. | Point out the review controls and audit history. Do not send a real customer email. |
| 4:40–7:30 | Task 3: open a labelled synthetic meeting, inspect requirements and estimate, approve it, then review Meeting 2 changes and the separate change order. | Explain evidence quotes, stable IDs, dependencies, and the approval gate. |
| 7:30–8:20 | Describe the documented hybrid-retrieval stall or a tested outage fallback. | Say the hybrid attempt stalled and its cause is unproven. Only demonstrate a failure behavior after it has been rehearsed. |
| 8:20–9:00 | Close on the three service roles and remaining evidence needs. | State that real recordings, live model comparison, and the final video remain outstanding. |

## Pre-record checklist

1. Read the problem statement you will provide; do not use synthetic scenario text as personal evidence.
2. Start from the documented Windows setup and confirm `/health` on ports 8001–8003.
3. Inspect the actual screens in a browser. Local browser access was unavailable to this rehearsal, so this remains for the presenter.
4. Keep fixture-only data and daily sync disabled. No paid Claude calls or live crawl are part of the recorded result.
5. Record the actual end-to-end presenter duration and the video location after recording. The 9-minute schedule is a target, not a measured result.
