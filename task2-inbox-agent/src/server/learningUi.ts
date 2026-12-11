import type {
  AutonomyAuditEvent,
  AutonomyControls,
  AutonomyKind,
  FewShotExample,
  LessonRecord,
  OutboxMessage,
  PromptPromotion,
  StoredEditAnalysis,
} from "../schemas/inbox.js";

function escapeHtml(text: string): string {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function sharedHeader(options: {
  activeNav: "inbox" | "learning" | "autonomy";
  controls: AutonomyControls;
  activePromptVersions: Record<string, string>;
  task1Healthy: boolean;
  isFixtureLlm: boolean;
  flashMessage?: string | null;
}): string {
  const draftVer = options.activePromptVersions["inbox_draft"] ?? "v1";
  const voiceVer = options.activePromptVersions["voice_guide"] ?? "v1";
  return `
  <header class="topbar">
    <div style="display:flex; align-items:center; gap:16px; flex-wrap:wrap;">
      <h1>Task 2 — Inbox Agent</h1>
      <nav class="nav-links" aria-label="Task 2 Screens">
        <a href="/" class="nav-link ${options.activeNav === "inbox" ? "active" : ""}">Inbox Review</a>
        <a href="/learning" class="nav-link ${options.activeNav === "learning" ? "active" : ""}">Learning &amp; Rollback</a>
        <a href="/autonomy" class="nav-link ${options.activeNav === "autonomy" ? "active" : ""}">Autonomy &amp; Outbox</a>
      </nav>
    </div>
    <div class="pill-row">
      <span class="top-pill">Prompts: voice_guide@${escapeHtml(voiceVer)} + inbox_draft@${escapeHtml(draftVer)}</span>
      <span class="top-pill">Daily Auto-Send: ${String(options.controls.auto_sent_today)}/${String(options.controls.daily_cap)}</span>
      <span class="top-pill ${options.controls.kill_switch_enabled ? "err" : "ok"}">
        Kill Switch: ${options.controls.kill_switch_enabled ? "HALTED" : "ARMED"}
      </span>
      <span class="top-pill ${options.task1Healthy ? "ok" : "err"}">
        Task 1 KB: ${options.task1Healthy ? "Connected" : "Degraded"}
      </span>
      <span class="top-pill">${options.isFixtureLlm ? "Fixture LLM Mode" : "Anthropic API Mode"}</span>
    </div>
  </header>
  ${options.flashMessage ? `<div class="flash">${escapeHtml(options.flashMessage)}</div>` : ""}`;
}

const SHARED_STYLES = `
  :root {
    --bg: #f1f5f9; --surface: #ffffff; --border: #cbd5e1; --text: #0f172a; --muted: #475569;
    --accent: #1d4ed8; --ok-bg: #dcfce7; --ok-fg: #166534; --warn-bg: #fef3c7; --warn-fg: #92400e;
    --err-bg: #fee2e2; --err-fg: #991b1b;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); font-size: 14px; }
  .topbar { background: #0f172a; color: #ffffff; padding: 12px 20px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }
  .topbar h1 { margin: 0; font-size: 1.05rem; }
  .nav-links { display: flex; gap: 8px; }
  .nav-link { color: #cbd5e1; text-decoration: none; padding: 5px 10px; border-radius: 6px; font-weight: 600; font-size: 0.84rem; border: 1px solid rgba(255,255,255,0.18); }
  .nav-link.active { background: #1d4ed8; color: #ffffff; border-color: #1d4ed8; }
  .pill-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .top-pill { background: rgba(255,255,255,0.12); padding: 4px 10px; border-radius: 999px; font-size: 0.78rem; color: #e2e8f0; }
  .top-pill.ok { background: #14532d; color: #dcfce7; }
  .top-pill.err { background: #7f1d1d; color: #fee2e2; }
  .flash { background: #e0f2fe; border-bottom: 1px solid #7dd3fc; color: #0c4a6e; padding: 9px 20px; font-weight: 500; }
  .wrap { max-width: 1280px; margin: 16px auto; padding: 0 20px; display: grid; gap: 16px; }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }
  .card h2 { margin: 0 0 10px; font-size: 1.05rem; }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 14px; }
  .meta-text { color: var(--muted); font-size: 0.82rem; }
  table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
  th { background: #f8fafc; font-weight: 700; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.74rem; font-weight: 700; text-transform: uppercase; }
  .badge-ok, .badge-active, .badge-promoted { background: var(--ok-bg); color: var(--ok-fg); }
  .badge-warn, .badge-eligible, .badge-candidate, .badge-scheduled_undo_window { background: var(--warn-bg); color: var(--warn-fg); }
  .badge-err, .badge-blocked, .badge-rejected { background: var(--err-bg); color: var(--err-fg); }
  .badge-neutral, .badge-draft_only, .badge-rolled_back, .badge-undone { background: #e2e8f0; color: #334155; }
  .btn-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .btn { padding: 7px 12px; border-radius: 6px; font-weight: 600; font-size: 0.84rem; cursor: pointer; border: 1px solid var(--border); background: #ffffff; color: var(--text); }
  .btn-primary { background: var(--accent); color: #ffffff; border-color: var(--accent); }
  .btn-warn { background: #be123c; color: #ffffff; border-color: #be123c; }
  .btn-secondary { background: #f8fafc; }
  pre { background: #f8fafc; border: 1px solid var(--border); padding: 8px; border-radius: 6px; font-size: 0.78rem; overflow-x: auto; white-space: pre-wrap; margin: 4px 0 0; }
  input[type="number"], input[type="text"] { border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; }
`;

export function renderLearningScreen(input: {
  controls: AutonomyControls;
  activePromptVersions: Record<string, string>;
  promotions: PromptPromotion[];
  lessons: LessonRecord[];
  analyses: StoredEditAnalysis[];
  fewShots: FewShotExample[];
  task1Healthy: boolean;
  isFixtureLlm: boolean;
  flashMessage?: string | null;
}): string {
  const promoRows =
    input.promotions.length === 0
      ? '<tr><td colspan="8" class="meta-text">No candidate evaluations run yet. Click "Run 15 Simulated Train Edits & Evaluate v2" above.</td></tr>'
      : input.promotions
          .map((p) => {
            const hb = p.holdout_baseline;
            const hc = p.holdout_candidate;
            const badgeClass =
              p.status === "promoted"
                ? "badge-promoted"
                : p.status === "rejected"
                  ? "badge-rejected"
                  : p.status === "rolled_back"
                    ? "badge-rolled_back"
                    : "badge-candidate";
            const rollbackBtn =
              p.status === "promoted"
                ? `<form method="post" action="/ui/learning/promotions/${encodeURIComponent(p.promotion_id)}/rollback">
                     <button class="btn btn-warn" type="submit">One-Click Rollback</button>
                   </form>`
                : p.rolled_back_at
                  ? `<span class="meta-text">Rolled back ${escapeHtml(p.rolled_back_at.slice(0, 19))}</span>`
                  : `<span class="meta-text">—</span>`;
            return `
              <tr>
                <td><strong>${escapeHtml(p.candidate_id)}</strong><div class="meta-text">${escapeHtml(p.prompt_bundle)}</div></td>
                <td><span class="badge ${badgeClass}">${escapeHtml(p.status)}</span></td>
                <td>${hb.reply_quality.toFixed(3)} -> <strong>${hc.reply_quality.toFixed(3)}</strong></td>
                <td>${hb.avg_edit_distance.toFixed(3)} -> <strong>${hc.avg_edit_distance.toFixed(3)}</strong></td>
                <td>${hb.groundedness_rate.toFixed(3)} -> <strong>${hc.groundedness_rate.toFixed(3)}</strong></td>
                <td>${hb.avg_cost_inr.toFixed(5)} -> <strong>${hc.avg_cost_inr.toFixed(5)}</strong> INR</td>
                <td>${hb.p95_latency_ms.toFixed(1)} -> <strong>${hc.p95_latency_ms.toFixed(1)}</strong> ms</td>
                <td>${rollbackBtn}<div class="meta-text">${escapeHtml(p.decision_reason)}</div></td>
              </tr>`;
          })
          .join("");

  const lessonRows =
    input.lessons.length === 0
      ? '<tr><td colspan="6" class="meta-text">No lessons extracted yet.</td></tr>'
      : input.lessons
          .map(
            (l) => `
          <tr>
            <td><span class="badge badge-${escapeHtml(l.status)}">${escapeHtml(l.status)}</span></td>
            <td>${escapeHtml(l.scope)} (${escapeHtml(l.intent)})</td>
            <td><code>${escapeHtml(l.normalized_key)}</code></td>
            <td>${escapeHtml(l.lesson_text)}</td>
            <td><strong>${String(l.evidence_count)}</strong> (${String(l.source_email_ids.length)} emails)</td>
            <td>${escapeHtml(l.severity)}</td>
          </tr>`
          )
          .join("");

  const diffRows =
    input.analyses.length === 0
      ? '<tr><td colspan="6" class="meta-text">No human edit diffs analyzed yet.</td></tr>'
      : input.analyses
          .slice(0, 20)
          .map(
            (a) => `
          <tr>
            <td><strong>${escapeHtml(a.email_id)}</strong><div class="meta-text">${escapeHtml(a.intent)} / ${escapeHtml(a.action)}</div></td>
            <td>${a.structured_diff.normalized_edit_distance.toFixed(4)}</td>
            <td>${a.analysis.categories.map((c) => `<span class="badge badge-neutral">${escapeHtml(c)}</span>`).join(" ")}</td>
            <td><span class="badge ${a.analysis.has_factual_or_policy_edit ? "badge-err" : "badge-neutral"}">${escapeHtml(a.analysis.severity)}</span></td>
            <td>${escapeHtml(a.analysis.one_sentence_lesson)}</td>
            <td><pre>${escapeHtml(a.structured_diff.summary)}</pre></td>
          </tr>`
          )
          .join("");

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Task 2 — Learning &amp; Rollback</title>
  <style>${SHARED_STYLES}</style>
</head>
<body>
  ${sharedHeader({
    activeNav: "learning",
    controls: input.controls,
    activePromptVersions: input.activePromptVersions,
    task1Healthy: input.task1Healthy,
    isFixtureLlm: input.isFixtureLlm,
    ...(input.flashMessage !== undefined ? { flashMessage: input.flashMessage } : {}),
  })}
  <main class="wrap">
    <section class="card">
      <h2>Learning Loop &amp; Holdout Promotion Gate</h2>
      <p class="meta-text">Train split (25 emails) drives edit analysis &amp; lesson activation (&ge; 2 independent edits); Dev split (15 emails) tunes before freezing candidate; Holdout split (22 emails) decides promotion strictly on quality improvement without cost, latency, or safety regression.</p>
      <div class="btn-row">
        <form method="post" action="/ui/learning/simulate-15">
          <button class="btn btn-primary" type="submit">Run 15 Simulated Train Edits &amp; Evaluate v2</button>
        </form>
        <form method="post" action="/ui/learning/test-rejected-candidate">
          <button class="btn btn-secondary" type="submit">Evaluate Verbose Candidate (Rejection Check)</button>
        </form>
      </div>
    </section>

    <section class="card">
      <h2>Prompt Version Promotions &amp; Holdout Scores Over Time (${String(input.promotions.length)})</h2>
      <table>
        <thead>
          <tr><th>Candidate</th><th>Status</th><th>Holdout Quality</th><th>Edit Dist</th><th>Grounded</th><th>Avg Cost</th><th>p95 Latency</th><th>Rollback &amp; Reason</th></tr>
        </thead>
        <tbody>${promoRows}</tbody>
      </table>
    </section>

    <section class="card">
      <h2>Lesson Memory (${String(input.lessons.length)} total &bull; Few-Shot Store: ${String(input.fewShots.length)} examples)</h2>
      <table>
        <thead>
          <tr><th>Status</th><th>Scope / Intent</th><th>Key</th><th>One-Sentence Lesson</th><th>Evidence</th><th>Severity</th></tr>
        </thead>
        <tbody>${lessonRows}</tbody>
      </table>
    </section>

    <section class="card">
      <h2>Recent Human Edit Diffs &amp; Categorization (${String(input.analyses.length)})</h2>
      <table>
        <thead>
          <tr><th>Email / Action</th><th>Norm Dist</th><th>Categories</th><th>Severity</th><th>Lesson</th><th>Diff Summary</th></tr>
        </thead>
        <tbody>${diffRows}</tbody>
      </table>
    </section>
  </main>
</body>
</html>`;
}

export function renderAutonomyScreen(input: {
  controls: AutonomyControls;
  activePromptVersions: Record<string, string>;
  kinds: AutonomyKind[];
  outbox: OutboxMessage[];
  audit: AutonomyAuditEvent[];
  task1Healthy: boolean;
  isFixtureLlm: boolean;
  flashMessage?: string | null;
}): string {
  const kindRows =
    input.kinds.length === 0
      ? '<tr><td colspan="7" class="meta-text">No autonomy kinds tracked yet. Review/send emails on Inbox Review to accumulate streaks.</td></tr>'
      : input.kinds
          .map((k) => {
            const actionBtn =
              k.status === "eligible"
                ? `<form method="post" action="/ui/autonomy/${encodeURIComponent(k.kind_key)}/activate">
                     <button class="btn btn-primary" type="submit">Activate Auto-Send</button>
                   </form>`
                : k.status === "active"
                  ? `<form method="post" action="/ui/autonomy/${encodeURIComponent(k.kind_key)}/demote">
                       <button class="btn btn-warn" type="submit">Demote to Draft-Only</button>
                     </form>`
                  : `<span class="meta-text">${k.status === "blocked" ? "Never auto-sent" : `Need ${String(Math.max(0, 20 - k.streak_count))} more`}</span>`;
            return `
              <tr>
                <td><code>${escapeHtml(k.kind_key)}</code></td>
                <td><span class="badge badge-${escapeHtml(k.status)}">${escapeHtml(k.status)}</span></td>
                <td><strong>${String(k.streak_count)}</strong> / 20</td>
                <td>${String(k.total_sends)}</td>
                <td>${String(k.total_demotions)}</td>
                <td>${escapeHtml(k.last_demotion_reason ?? "—")}<div class="meta-text">${escapeHtml(k.prompt_version ?? "")}</div></td>
                <td>${actionBtn}</td>
              </tr>`;
          })
          .join("");

  const outboxRows =
    input.outbox.length === 0
      ? '<tr><td colspan="6" class="meta-text">Outbox is empty.</td></tr>'
      : input.outbox
          .slice(0, 25)
          .map((m) => {
            const undoBtn =
              m.is_auto_send && m.delivery_state === "scheduled_undo_window"
                ? `<form method="post" action="/ui/outbox/${encodeURIComponent(m.outbox_id)}/undo">
                     <button class="btn btn-warn" type="submit">Undo Auto-Send</button>
                   </form>`
                : `<span class="meta-text">${m.undone_at ? `Undone ${escapeHtml(m.undone_at.slice(0, 19))}` : "—"}</span>`;
            return `
              <tr>
                <td><code>${escapeHtml(m.outbox_id)}</code></td>
                <td>${escapeHtml(m.to_email)}<div class="meta-text">${escapeHtml(m.subject)}</div></td>
                <td>${m.is_auto_send ? `Auto-Send (${escapeHtml(m.kind_key ?? "")})` : escapeHtml(m.outcome_action)}</td>
                <td><span class="badge badge-${escapeHtml(m.delivery_state)}">${escapeHtml(m.delivery_state)}</span></td>
                <td>${m.undo_expires_at ? escapeHtml(m.undo_expires_at.slice(0, 19)) : "—"}</td>
                <td>${undoBtn}</td>
              </tr>`;
          })
          .join("");

  const auditRows =
    input.audit.length === 0
      ? '<tr><td colspan="5" class="meta-text">No audit events recorded yet.</td></tr>'
      : input.audit
          .slice(0, 35)
          .map(
            (e) => `
          <tr>
            <td><code>${escapeHtml(e.created_at.slice(0, 19))}</code></td>
            <td><code>${escapeHtml(e.kind_key)}</code></td>
            <td><strong>${escapeHtml(e.event_type)}</strong><div class="meta-text">${escapeHtml(e.prev_status ?? "")} -&gt; ${escapeHtml(e.next_status ?? "")}</div></td>
            <td>${escapeHtml(e.reason)}</td>
            <td>${escapeHtml(e.actor)}</td>
          </tr>`
          )
          .join("");

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Task 2 — Autonomy Ledger &amp; Outbox</title>
  <style>${SHARED_STYLES}</style>
</head>
<body>
  ${sharedHeader({
    activeNav: "autonomy",
    controls: input.controls,
    activePromptVersions: input.activePromptVersions,
    task1Healthy: input.task1Healthy,
    isFixtureLlm: input.isFixtureLlm,
    ...(input.flashMessage !== undefined ? { flashMessage: input.flashMessage } : {}),
  })}
  <main class="wrap">
    <section class="card">
      <h2>Safety Controls &amp; Policy Thresholds</h2>
      <p class="meta-text">Unchanged qualifying threshold: normalized word edit distance &le; <strong>${input.controls.unchanged_edit_distance_threshold.toFixed(2)}</strong> without factual/policy edits. Undo window: <strong>${String(input.controls.undo_window_seconds)}s</strong> (5 min). Rolling quality floor (last 10): <strong>${input.controls.rolling_quality_threshold.toFixed(2)}</strong>.</p>
      <div class="btn-row">
        <form method="post" action="/ui/autonomy/kill-switch">
          <input type="hidden" name="enabled" value="${input.controls.kill_switch_enabled ? "false" : "true"}">
          <button class="btn ${input.controls.kill_switch_enabled ? "btn-primary" : "btn-warn"}" type="submit">
            ${input.controls.kill_switch_enabled ? "Clear Global Kill Switch" : "Activate Global Kill Switch"}
          </button>
        </form>
        <form method="post" action="/ui/autonomy/daily-cap" style="display:flex; gap:8px; align-items:center;">
          <label for="cap-input"><strong>Daily Cap:</strong></label>
          <input id="cap-input" type="number" name="daily_cap" min="1" max="500" value="${String(input.controls.daily_cap)}">
          <button class="btn btn-secondary" type="submit">Update Cap</button>
        </form>
        <form method="post" action="/ui/autonomy/check-kb-drift">
          <button class="btn btn-secondary" type="submit">Check Task 1 KB Drift</button>
        </form>
      </div>
    </section>

    <section class="card">
      <h2>Autonomy Ledger by Kind = (intent, sub_intent, risk_tier)</h2>
      <table>
        <thead>
          <tr><th>Kind Key</th><th>Status</th><th>Consecutive Streak</th><th>Total Sends</th><th>Demotions</th><th>Last Demotion / Prompt</th><th>Action</th></tr>
        </thead>
        <tbody>${kindRows}</tbody>
      </table>
    </section>

    <section class="card">
      <h2>Local Test Outbox &amp; 5-Minute Undo Window (${String(input.outbox.length)})</h2>
      <table>
        <thead>
          <tr><th>Outbox ID</th><th>Recipient &amp; Subject</th><th>Type</th><th>Delivery State</th><th>Undo Expires</th><th>Control</th></tr>
        </thead>
        <tbody>${outboxRows}</tbody>
      </table>
    </section>

    <section class="card">
      <h2>Autonomy Audit Trail (${String(input.audit.length)})</h2>
      <table>
        <thead>
          <tr><th>Timestamp</th><th>Kind</th><th>Event</th><th>Reason</th><th>Actor</th></tr>
        </thead>
        <tbody>${auditRows}</tbody>
      </table>
    </section>
  </main>
</body>
</html>`;
}
