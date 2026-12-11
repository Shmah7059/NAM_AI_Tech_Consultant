import type { FollowupItem, OutboxMessage } from "../schemas/inbox.js";
import type { InboxDashboardCounts, InboxEmailDetail, InboxQueueItem } from "../storage/inboxStore.js";

function escapeHtml(text: string): string {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function resolvePublicUrl(rawUrl: string, task1BaseUrl: string): string {
  const trimmed = rawUrl.trim();
  if (/^https?:\/\//i.test(trimmed)) return trimmed;
  if (trimmed.startsWith("/")) {
    return `${task1BaseUrl.replace(/\/+$/, "")}${trimmed}`;
  }
  return "#";
}

function riskBadgeClass(risk: string): string {
  if (risk === "critical" || risk === "high") return `badge-risk-${risk}`;
  if (risk === "medium") return "badge-risk-medium";
  return "badge-risk-low";
}

function statusBadgeClass(status: string): string {
  if (
    status === "approved_sent" ||
    status === "edited_sent" ||
    status === "manual_sent" ||
    status === "auto_sent"
  ) {
    return "badge-sent";
  }
  if (status === "escalated") return "badge-escalated";
  if (status === "snoozed" || status === "auto_sent_undone") return "badge-snoozed";
  if (status === "ignored") return "badge-ignored";
  return "badge-pending";
}

export interface ThreePaneRenderInput {
  emails: InboxQueueItem[];
  selected: InboxEmailDetail | null;
  followups: FollowupItem[];
  outbox: OutboxMessage[];
  counts: InboxDashboardCounts;
  activeFilter: string;
  task1BaseUrl: string;
  task1Healthy: boolean;
  task1StatusMessage: string;
  isFixtureLlm: boolean;
  killSwitchEnabled?: boolean;
  dailyCap?: number;
  autoSentToday?: number;
  flashMessage?: string | null;
}

export function renderThreePanePage(input: ThreePaneRenderInput): string {
  const filter = input.activeFilter;
  const selectedId = input.selected?.email.email_id ?? "";

  const leftListHtml =
    filter === "outbox"
      ? input.outbox.length === 0
        ? '<p class="muted">Local test outbox is empty.</p>'
        : input.outbox
            .map(
              (m) => `
        <div class="email-item ${m.email_id === selectedId ? "active" : ""}">
          <a href="/?email_id=${encodeURIComponent(m.email_id)}&filter=outbox" style="text-decoration:none; color:inherit; display:block;">
            <div class="chip-row">
              <span class="badge badge-sent">${escapeHtml(m.outcome_action)}</span>
              <span class="badge badge-neutral">${escapeHtml(m.delivery_state)}</span>
              <span class="meta-text">${escapeHtml(m.sent_at.slice(0, 16))}</span>
            </div>
            <div class="email-subject">${escapeHtml(m.subject)}</div>
            <div class="meta-text">To: ${escapeHtml(m.to_email)} · Actor: ${escapeHtml(m.actor)}</div>
          </a>
          ${
            m.is_auto_send && m.delivery_state === "scheduled_undo_window"
              ? `<form method="post" action="/ui/outbox/${encodeURIComponent(m.outbox_id)}/undo" style="margin-top:6px;">
                   <button class="btn btn-warn" type="submit">Undo Auto-Send</button>
                 </form>`
              : ""
          }
        </div>`
            )
            .join("")
      : filter === "we_owe_reply" || filter === "waiting_on_customer"
        ? input.followups.filter((f) => f.bucket === filter).length === 0
          ? `<p class="muted">No items in ${escapeHtml(filter)}.</p>`
          : input.followups
              .filter((f) => f.bucket === filter)
              .map(
                (f) => `
        <a class="email-item ${f.email_id === selectedId ? "active" : ""}" href="/?email_id=${encodeURIComponent(f.email_id)}&filter=${encodeURIComponent(filter)}">
          <div class="chip-row">
            <span class="badge badge-followup">${escapeHtml(f.bucket)}</span>
            <span class="meta-text">Due ${escapeHtml(f.due_at.slice(0, 10))}</span>
          </div>
          <div class="email-subject">${escapeHtml(f.subject)}</div>
          <div class="meta-text">${escapeHtml(f.from_email)} · ${escapeHtml(f.reason)}</div>
        </a>`
              )
              .join("")
        : input.emails.length === 0
          ? '<p class="muted">No emails queued yet. Ingest sample corpus or send a POST /api/inbound webhook.</p>'
          : input.emails
              .map((item) => {
                const e = item.email;
                const cls = item.classification;
                return `
        <a class="email-item ${e.email_id === selectedId ? "active" : ""}" href="/?email_id=${encodeURIComponent(e.email_id)}&filter=${encodeURIComponent(filter)}">
          <div class="chip-row">
            <span class="badge badge-intent">${escapeHtml(cls.intent)}</span>
            <span class="badge ${riskBadgeClass(cls.risk_tier)}">${escapeHtml(cls.risk_tier)}</span>
            <span class="badge ${statusBadgeClass(item.status)}">${escapeHtml(item.status)}</span>
            ${cls.injection_detected ? '<span class="badge badge-risk-critical">injection</span>' : ""}
          </div>
          <div class="email-subject">${escapeHtml(e.subject)}</div>
          <div class="meta-text">${escapeHtml(e.from_name)} &lt;${escapeHtml(e.from_email)}&gt; · ${escapeHtml(e.language.toUpperCase())}</div>
        </a>`;
              })
              .join("");

  const middlePaneHtml = input.selected
    ? (() => {
        const d = input.selected;
        const e = d.email;
        const cls = d.classification;
        const attHtml =
          e.attachments.length === 0
            ? ""
            : `<div class="subcard">
                <strong>Attachments (${String(e.attachments.length)})</strong>
                <ul class="clean-list">
                  ${e.attachments
                    .map(
                      (a) =>
                        `<li><code>${escapeHtml(a.filename)}</code> (${escapeHtml(a.content_type)})${
                          a.description ? ` — ${escapeHtml(a.description)}` : ""
                        }</li>`
                    )
                    .join("")}
                </ul>
              </div>`;
        const safetyWarn =
          cls.injection_detected || cls.pii_detected
            ? `<div class="alert-warn">
                ${cls.injection_detected ? "<strong>Prompt-injection attempt flagged inside email body.</strong> Untrusted directives isolated. " : ""}
                ${cls.pii_detected ? `PII indicators redacted in logs (${escapeHtml(e.pii_signals.join(", ") || "detected")}).` : ""}
              </div>`
            : "";
        const fuBox = d.followup
          ? `<div class="subcard">
              <strong>Follow-up State:</strong>
              <span class="badge badge-followup">${escapeHtml(d.followup.bucket)}</span>
              · Due: <code>${escapeHtml(d.followup.due_at.slice(0, 10))}</code>
              <div class="meta-text">${escapeHtml(d.followup.reason)}</div>
            </div>`
          : "";
        return `
          <div class="chip-row">
            <span class="badge badge-intent">${escapeHtml(cls.intent)} / ${escapeHtml(cls.sub_intent)}</span>
            <span class="badge ${riskBadgeClass(cls.risk_tier)}">Risk: ${escapeHtml(cls.risk_tier)}</span>
            <span class="badge badge-neutral">Lang: ${escapeHtml(e.language)}</span>
            <span class="badge badge-neutral">Sentiment: ${escapeHtml(cls.sentiment)}</span>
          </div>
          <h2>${escapeHtml(e.subject)}</h2>
          <div class="meta-block">
            <div><strong>From:</strong> ${escapeHtml(e.from_name)} &lt;${escapeHtml(e.from_email)}&gt;</div>
            <div><strong>Thread:</strong> <code>${escapeHtml(e.thread_id)}</code> · <strong>Message-ID:</strong> <code>${escapeHtml(e.message_id)}</code></div>
            <div><strong>Received:</strong> ${escapeHtml(e.received_at)}${e.split ? ` · <strong>Split:</strong> ${escapeHtml(e.split)}` : ""}</div>
          </div>
          ${safetyWarn}
          ${fuBox}
          ${attHtml}
          <div class="email-body">${escapeHtml(e.normalized_body).replaceAll("\n", "<br>")}</div>
        `;
      })()
    : '<p class="muted">Select an email from the left pane to inspect its content and triage metadata.</p>';

  const rightPaneHtml = input.selected
    ? (() => {
        const d = input.selected;
        const ret = d.retrieved;
        const reviewBox = `
          <div class="${d.auto_send_allowed ? "alert-ok" : "alert-warn"}">
            <div><strong>Auto-Send Allowed:</strong> ${d.auto_send_allowed ? "YES (Low-risk & verified)" : "NO — Human approval required"} · <strong>Confidence:</strong> ${d.draft.confidence.toFixed(2)} · <strong>Guard:</strong> ${d.guard.grounded ? "GROUNDED" : "VIOLATION"}</div>
            ${d.review_reason ? `<div style="margin-top:4px;"><strong>Review reason:</strong> ${escapeHtml(d.review_reason)}</div>` : ""}
            ${d.expert_task_id ? `<div style="margin-top:4px;"><strong>Task 1 Expert Task:</strong> <code>${escapeHtml(d.expert_task_id)}</code></div>` : ""}
          </div>
        `;
        const degradedNotice = !ret.task1_available
          ? `<div class="alert-err">Task 1 Knowledge Brain degraded/offline (${escapeHtml(ret.degraded_reason ?? "unreachable")}). Draft queued with zero unverified KB assertions.</div>`
          : "";

        const citHtml =
          d.draft.citations.length === 0
            ? '<p class="meta-text">No KB citations attached to this draft.</p>'
            : `<div class="card-grid">
                ${d.draft.citations
                  .map(
                    (c) => `
                  <div class="subcard">
                    <a href="${escapeHtml(resolvePublicUrl(c.url, input.task1BaseUrl))}" target="_blank" rel="noopener"><strong>${escapeHtml(c.title)}</strong></a>
                    <div class="meta-text">Article <code>${escapeHtml(c.article_id)}</code></div>
                    <div class="meta-text" style="margin-top:4px;">${escapeHtml(c.snippet)}</div>
                  </div>`
                  )
                  .join("")}
              </div>`;

        const imgHtml =
          ret.images.length === 0 && d.draft.image_urls.length === 0
            ? ""
            : `<div class="card-grid" style="margin-top:8px;">
                ${ret.images
                  .map(
                    (img) => `
                  <div class="subcard">
                    <img src="${escapeHtml(resolvePublicUrl(img.url, input.task1BaseUrl))}" alt="${escapeHtml(img.alt_text)}" style="max-width:100%; border-radius:6px; border:1px solid #cbd5e1;">
                    <div class="meta-text">${escapeHtml(img.caption)}</div>
                  </div>`
                  )
                  .join("")}
              </div>`;

        const outcomeHtml =
          d.outcomes.length === 0
            ? '<p class="meta-text">No human actions recorded on this email yet.</p>'
            : `<ul class="clean-list">
                ${d.outcomes
                  .map(
                    (o) => `
                  <li>
                    <span class="badge badge-neutral">${escapeHtml(o.action)}</span>
                    by <strong>${escapeHtml(o.actor)}</strong> at <code>${escapeHtml(o.created_at.slice(0, 19))}</code>
                    ${o.notes ? `<div class="meta-text">${escapeHtml(o.notes)}</div>` : ""}
                  </li>`
                  )
                  .join("")}
              </ul>`;

        return `
          ${reviewBox}
          ${degradedNotice}
          <form method="post" action="/ui/emails/${encodeURIComponent(d.email.email_id)}/action" class="draft-form">
            <label for="subject-input">Reply Subject</label>
            <input id="subject-input" name="subject" type="text" value="${escapeHtml(d.draft.subject)}" required>

            <label for="body-input" style="margin-top:10px;">Reply Draft</label>
            <textarea id="body-input" name="body" rows="10" required>${escapeHtml(d.draft.body)}</textarea>

            <div class="two-col">
              <div>
                <label for="actor-input">Reviewer / Actor</label>
                <input id="actor-input" name="actor" type="text" value="support-consultant" required>
              </div>
              <div>
                <label for="snooze-days">Follow-up Days / Snooze</label>
                <input id="snooze-days" name="followup_days" type="number" min="1" max="90" value="${String(Math.max(1, d.draft.suggested_followup_days || 3))}">
              </div>
            </div>

            <div class="btn-row">
              <button class="btn btn-primary" type="submit" name="action" value="send_as_is">Send as is</button>
              <button class="btn btn-secondary" type="submit" name="action" value="edit_and_send">Edit and send</button>
              <button class="btn btn-secondary" type="submit" name="action" value="write_my_own">Write my own</button>
              <button class="btn btn-warn" type="submit" name="action" value="escalate_to_expert">Escalate to expert</button>
              <button class="btn btn-secondary" type="submit" name="action" value="snooze">Snooze for follow-up</button>
            </div>
          </form>

          <h3 style="margin-top:16px;">Cited Knowledge Base Articles &amp; Screenshots</h3>
          ${citHtml}
          ${imgHtml}

          <h3 style="margin-top:16px;">Recorded Outcomes (Prompt 7 Edit Signal)</h3>
          ${outcomeHtml}
        `;
      })()
    : '<p class="muted">Select an email to review the grounded AI draft, citations, and actions.</p>';

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Task 2 — Inbox Agent</title>
  <style>
    :root {
      --bg: #f1f5f9; --surface: #ffffff; --border: #cbd5e1; --text: #0f172a; --muted: #475569;
      --accent: #1d4ed8; --ok-bg: #dcfce7; --ok-fg: #166534; --warn-bg: #fef3c7; --warn-fg: #92400e;
      --err-bg: #fee2e2; --err-fg: #991b1b;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); font-size: 14px; }
    .topbar { background: #0f172a; color: #ffffff; padding: 12px 20px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }
    .topbar h1 { margin: 0; font-size: 1.05rem; }
    .pill-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    .top-pill { background: rgba(255,255,255,0.12); padding: 4px 10px; border-radius: 999px; font-size: 0.8rem; color: #e2e8f0; text-decoration: none; }
    .top-pill.ok { background: #14532d; color: #dcfce7; }
    .top-pill.err { background: #7f1d1d; color: #fee2e2; }
    .toolbar { background: #ffffff; border-bottom: 1px solid var(--border); padding: 10px 20px; display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between; }
    .filter-tabs a { display: inline-block; padding: 5px 10px; border-radius: 6px; text-decoration: none; color: var(--text); border: 1px solid var(--border); margin-right: 4px; background: #f8fafc; }
    .filter-tabs a.active { background: var(--accent); color: #ffffff; border-color: var(--accent); }
    .flash { background: #e0f2fe; border-bottom: 1px solid #7dd3fc; color: #0c4a6e; padding: 8px 20px; font-weight: 500; }
    .three-pane { display: grid; grid-template-columns: 320px 1fr 1.1fr; gap: 12px; padding: 12px 20px; align-items: start; }
    @media (max-width: 1080px) { .three-pane { grid-template-columns: 1fr; } }
    .pane { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px; min-height: 76vh; }
    .email-item { display: block; text-decoration: none; color: inherit; border: 1px solid var(--border); border-radius: 8px; padding: 10px; margin-bottom: 8px; background: #ffffff; }
    .email-item:hover { background: #f8fafc; }
    .email-item.active { border-color: var(--accent); background: #eff6ff; }
    .email-subject { font-weight: 600; margin: 5px 0 3px; }
    .meta-text { color: var(--muted); font-size: 0.8rem; }
    .chip-row { display: flex; flex-wrap: wrap; gap: 5px; align-items: center; }
    .badge { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 0.72rem; font-weight: 700; text-transform: uppercase; }
    .badge-intent { background: #e0e7ff; color: #3730a3; }
    .badge-risk-low { background: var(--ok-bg); color: var(--ok-fg); }
    .badge-risk-medium { background: var(--warn-bg); color: var(--warn-fg); }
    .badge-risk-high, .badge-risk-critical { background: var(--err-bg); color: var(--err-fg); }
    .badge-sent { background: #ccfbf1; color: #115e59; }
    .badge-pending { background: #fef9c3; color: #854d0e; }
    .badge-escalated { background: #fce7f3; color: #9d174d; }
    .badge-snoozed, .badge-ignored, .badge-neutral { background: #e2e8f0; color: #334155; }
    .badge-followup { background: #dbeafe; color: #1e40af; }
    .meta-block { background: #f8fafc; border: 1px solid var(--border); border-radius: 8px; padding: 10px; margin: 10px 0; font-size: 0.84rem; }
    .email-body { border: 1px solid var(--border); border-radius: 8px; padding: 12px; background: #ffffff; line-height: 1.55; white-space: normal; }
    .subcard { border: 1px solid var(--border); border-radius: 8px; padding: 9px; margin-bottom: 10px; background: #f8fafc; }
    .card-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 8px; }
    .alert-ok { background: var(--ok-bg); border: 1px solid #86efac; color: var(--ok-fg); padding: 10px; border-radius: 8px; margin-bottom: 12px; }
    .alert-warn { background: var(--warn-bg); border: 1px solid #fcd34d; color: var(--warn-fg); padding: 10px; border-radius: 8px; margin-bottom: 12px; }
    .alert-err { background: var(--err-bg); border: 1px solid #fca5a5; color: var(--err-fg); padding: 10px; border-radius: 8px; margin-bottom: 12px; }
    label { display: block; font-weight: 600; margin-bottom: 4px; font-size: 0.84rem; }
    input[type="text"], input[type="number"], textarea { width: 100%; border: 1px solid var(--border); border-radius: 6px; padding: 8px; font-family: inherit; font-size: 0.9rem; }
    .two-col { display: grid; grid-template-columns: 1fr 160px; gap: 10px; margin-top: 8px; }
    .btn-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
    .btn { padding: 8px 12px; border-radius: 6px; font-weight: 600; font-size: 0.84rem; cursor: pointer; border: 1px solid var(--border); background: #ffffff; color: var(--text); }
    .btn-primary { background: var(--accent); color: #ffffff; border-color: var(--accent); }
    .btn-warn { background: #be123c; color: #ffffff; border-color: #be123c; }
    .muted { color: var(--muted); }
    .clean-list { margin: 6px 0 0; padding-left: 18px; }
  </style>
</head>
<body>
  <header class="topbar">
    <div style="display:flex; align-items:center; gap:16px; flex-wrap:wrap;">
      <h1>Task 2 — Customer Inbox Agent</h1>
      <nav aria-label="Task 2 Screens" style="display:flex; gap:8px;">
        <a href="/" class="top-pill" style="background:#1d4ed8; color:#ffffff;">Inbox Review</a>
        <a href="/learning" class="top-pill">Learning &amp; Rollback</a>
        <a href="/autonomy" class="top-pill">Autonomy &amp; Outbox</a>
      </nav>
    </div>
    <div class="pill-row">
      <span class="top-pill">Total: ${String(input.counts.total_emails)}</span>
      <span class="top-pill">Pending Review: ${String(input.counts.pending_review)}</span>
      <span class="top-pill">Auto-Send Today: ${String(input.autoSentToday ?? 0)}/${String(input.dailyCap ?? 20)}</span>
      <span class="top-pill ${input.killSwitchEnabled ? "err" : "ok"}">Kill Switch: ${input.killSwitchEnabled ? "HALTED" : "ARMED"}</span>
      <span class="top-pill ${input.task1Healthy ? "ok" : "err"}">
        Task 1 KB: ${input.task1Healthy ? "Connected" : `Degraded (${escapeHtml(input.task1StatusMessage)})`}
      </span>
      <span class="top-pill">${input.isFixtureLlm ? "Fixture LLM Mode" : "Anthropic API Mode"}</span>
    </div>
  </header>

  <div class="toolbar">
    <div class="filter-tabs">
      <a href="/?filter=all" class="${filter === "all" ? "active" : ""}">All Inbox (${String(input.counts.total_emails)})</a>
      <a href="/?filter=pending_review" class="${filter === "pending_review" ? "active" : ""}">Pending Review (${String(input.counts.pending_review)})</a>
      <a href="/?filter=we_owe_reply" class="${filter === "we_owe_reply" ? "active" : ""}">We Owe Reply (${String(input.counts.we_owe_reply)})</a>
      <a href="/?filter=waiting_on_customer" class="${filter === "waiting_on_customer" ? "active" : ""}">Waiting Customer (${String(input.counts.waiting_on_customer)})</a>
      <a href="/?filter=outbox" class="${filter === "outbox" ? "active" : ""}">Test Outbox (${String(input.counts.outbox_count)})</a>
    </div>
    <form method="post" action="/ui/ingest-corpus" style="display:flex; gap:8px; align-items:center;">
      <button class="btn btn-secondary" type="submit">Load Train/Dev Corpus</button>
    </form>
  </div>

  ${input.flashMessage ? `<div class="flash">${escapeHtml(input.flashMessage)}</div>` : ""}

  <main class="three-pane">
    <section class="pane" aria-label="Inbox List">
      ${leftListHtml}
    </section>
    <section class="pane" aria-label="Selected Email">
      ${middlePaneHtml}
    </section>
    <section class="pane" aria-label="AI Draft & Actions">
      ${rightPaneHtml}
    </section>
  </main>
</body>
</html>`;
}
