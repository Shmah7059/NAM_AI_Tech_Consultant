import { mkdtempSync, rmSync } from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it } from "vitest";
import { Task1RestClient } from "../src/clients/task1Client.js";
import { loadConfig } from "../src/config.js";
import { runCorpusEvaluation } from "../src/eval/runCorpusEval.js";
import { buildApp } from "../src/index.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const TASK2_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

const tempDirs: string[] = [];
const httpServers: http.Server[] = [];

function makeTempDir(): string {
  const d = mkdtempSync(path.join(os.tmpdir(), "task2-e2e-"));
  tempDirs.push(d);
  return d;
}

afterEach(async () => {
  while (httpServers.length > 0) {
    const s = httpServers.pop();
    if (s) {
      await new Promise<void>((resolve) => {
        s.close(() => {
          resolve();
        });
      });
    }
  }
  while (tempDirs.length > 0) {
    const d = tempDirs.pop();
    if (d) rmSync(d, { recursive: true, force: true });
  }
});

interface FakeTask1Article {
  article_id: string;
  title: string;
  url: string;
  snippet: string;
  keywords: string[];
  image?: { image_id: string; caption: string; url: string };
}

const FAKE_KB: FakeTask1Article[] = [
  {
    article_id: "5000558363",
    title: "Emails: Managing Domain Mailboxes",
    url: "https://support.brilliantdirectories.com/support/solutions/articles/5000558363",
    snippet: "Open Mailboxes tab, click Connect Live Domain, default storage quota is 2048 MB.",
    keywords: ["mailboxes", "connect", "live domain", "2048", "dkim", "मेलबॉक्स", "फॉरवर्डर्स"],
    image: {
      image_id: "img_mail_1",
      caption: "Manage Email Accounts showing Mailboxes tab and Connect Live Domain button.",
      url: "/ui/images/0000000000000000000000000000000000000000000000000000000000000001",
    },
  },
  {
    article_id: "5000558373",
    title: "Emails: Email Forwarders & SPF",
    url: "https://support.brilliantdirectories.com/support/solutions/articles/5000558373",
    snippet: "Forwarders route role emails without consuming paid mailbox seats; add SPF include.",
    keywords: ["forwarder", "forwarders", "sales@", "spf", "mailbox seats"],
  },
  {
    article_id: "5000558475",
    title: "Import Members via CSV File",
    url: "https://support.brilliantdirectories.com/support/solutions/articles/5000558475",
    snippet: "Uncheck Send Welcome Email during CSV bulk import to skip welcome emails silently.",
    keywords: ["csv", "import", "welcome email", "spreadsheet", "utf-8", "सीएसवी", "इम्पोर्ट"],
  },
  {
    article_id: "5000559709",
    title: "Custom CSS Overrides in Design Settings",
    url: "https://support.brilliantdirectories.com/support/solutions/articles/5000559709",
    snippet: "Paste custom rules in Additional CSS inside Design Settings so core updates preserve them.",
    keywords: ["css", "additional css", "design settings", "overwrite"],
  },
  {
    article_id: "5000558389",
    title: "Social Media Open Graph & Twitter Card Tab",
    url: "https://support.brilliantdirectories.com/support/solutions/articles/5000558389",
    snippet: "Upload Open Graph fallback image and choose Summary Card with Large Image.",
    keywords: ["twitter", "open graph", "fallback", "social", "respaldo"],
  },
  {
    article_id: "5000567728",
    title: "Subscription Cancellation vs Refund Policy",
    url: "https://support.brilliantdirectories.com/support/solutions/articles/5000567728",
    snippet: "Stopping recurring billing cancels future renewals; retroactive refunds require policy review.",
    keywords: ["refund", "cancel", "recurring", "subscription policy", "cancellation"],
  },
  {
    article_id: "5000649876",
    title: "Support Scope: Going the Extra Mile vs Custom Project",
    url: "https://support.brilliantdirectories.com/support/solutions/articles/5000649876",
    snippet: "Standard support goes the extra mile on built-in settings; custom integrations need a custom project scope.",
    keywords: ["extra mile", "custom project", "scoping", "escrow", "mls idx"],
  },
  {
    article_id: "5000662041",
    title: "Directory Search Radius & Sort Settings",
    url: "https://support.brilliantdirectories.com/support/solutions/articles/5000662041",
    snippet: "Default search uses Distance Nearest with a 50-mile radius cap.",
    keywords: ["radius", "distance nearest", "50", "search settings", "search isn't working"],
  },
  {
    article_id: "5000665570",
    title: "SSL Certificate & Force HTTPS Redirect",
    url: "https://support.brilliantdirectories.com/support/solutions/articles/5000665570",
    snippet: "Click Force HTTPS Redirect in SSL Manager; DNS propagation takes one to four hours.",
    keywords: ["ssl", "https", "force https", "one to four hours", "redirección", "tls"],
    image: {
      image_id: "img_ssl_1",
      caption: "SSL Manager screen showing Force HTTPS button",
      url: "/ui/images/0000000000000000000000000000000000000000000000000000000000000002",
    },
  },
  {
    article_id: "5000701001",
    title: "Stripe Payment Gateway Webhooks",
    url: "https://support.brilliantdirectories.com/support/solutions/articles/5000701001",
    snippet: "Subscribe to invoice.payment_failed and customer.subscription.deleted using whsec_ signing secret.",
    keywords: ["stripe", "webhook", "whsec_", "invoice.payment_failed", "customer.subscription.deleted"],
    image: {
      image_id: "img_stripe_1",
      caption: "Stripe Webhooks configuration showing whsec_ and required events",
      url: "/ui/images/0000000000000000000000000000000000000000000000000000000000000003",
    },
  },
  {
    article_id: "5000702002",
    title: "301 Redirect Manager SEO Rules",
    url: "https://support.brilliantdirectories.com/support/solutions/articles/5000702002",
    snippet: "Map legacy URLs with 301 Redirect Manager to preserve SEO rankings and avoid 404 errors.",
    keywords: ["301", "redirect", "404", "migration"],
  },
  {
    article_id: "5000703003",
    title: "Community Post Moderation & CAPTCHA",
    url: "https://support.brilliantdirectories.com/support/solutions/articles/5000703003",
    snippet: "Require administrator approval and CAPTCHA before community posts appear live.",
    keywords: ["moderate", "moderation", "approval", "captcha", "administrator", "unreviewed"],
  },
  {
    article_id: "5000704004",
    title: "Mid-Cycle Upgrade Proration & Grace Window",
    url: "https://support.brilliantdirectories.com/support/solutions/articles/5000704004",
    snippet: "Upgrades apply automatic proration credits; failed renewals grant a 7-day grace window.",
    keywords: ["proration", "grace", "7-day", "upgrade"],
  },
  {
    article_id: "5000619186",
    title: "Monthly Member Profile Engagement Analytics",
    url: "https://support.brilliantdirectories.com/support/solutions/articles/5000619186",
    snippet: "Monthly reports record impressions, website link clicks, and contact inquiries.",
    keywords: ["impressions", "clicks", "inquiries", "analytics", "engagement", "metrics"],
  },
];

async function startFakeTask1Server(): Promise<{
  baseUrl: string;
  expertPosts: Array<{ question: string; source: string }>;
  askCount: () => number;
  stop: () => Promise<void>;
}> {
  const expertPosts: Array<{ question: string; source: string }> = [];
  let asks = 0;

  const findMatches = (q: string): FakeTask1Article[] => {
    const lower = q.toLowerCase();
    return FAKE_KB.filter((a) => a.keywords.some((kw) => lower.includes(kw.toLowerCase())));
  };

  const srv = http.createServer((req, res) => {
    const url = req.url ?? "";
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const rawBody = Buffer.concat(chunks).toString("utf-8");
      if (url === "/v1/health" || url === "/health") {
        res.writeHead(200, { "Content-Type": "application/json", "X-Request-ID": "t1-h" });
        res.end(
          JSON.stringify({
            status: "ok",
            service: "task1-knowledge-brain",
            version: "0.1.0",
            kb_snapshot_at: "2026-12-11T00:00:00Z",
            request_id: "t1-h",
          })
        );
        return;
      }
      if (req.headers["x-api-key"] !== "dev-task1-api-key") {
        res.writeHead(401, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ error: { code: "unauthorized", message: "Bad API key", request_id: "u", details: null } }));
        return;
      }
      if (url === "/v1/search" && req.method === "POST") {
        const body = JSON.parse(rawBody) as { query: string };
        const matched = findMatches(body.query).slice(0, 4);
        res.writeHead(200, { "Content-Type": "application/json", "X-Request-ID": "t1-s" });
        res.end(
          JSON.stringify({
            query: body.query,
            passages: matched.map((m, idx) => ({
              chunk_id: `chk_${m.article_id}`,
              article_id: m.article_id,
              title: m.title,
              url: m.url,
              category: "Docs",
              folder: "General",
              chunk_type: "text",
              score: 0.9 - idx * 0.05,
              snippet: m.snippet,
              text: m.snippet,
              image_ids: m.image ? [m.image.image_id] : [],
              image_url: m.image ? m.image.url : null,
              article_hash: "h1",
            })),
            total: matched.length,
            kb_snapshot_at: "2026-12-11T00:00:00Z",
            request_id: "t1-s",
          })
        );
        return;
      }
      if (url === "/v1/ask" && req.method === "POST") {
        asks++;
        const body = JSON.parse(rawBody) as { question: string };
        const matched = findMatches(body.question).slice(0, 2);
        res.writeHead(200, { "Content-Type": "application/json", "X-Request-ID": "t1-a" });
        res.end(
          JSON.stringify({
            answer_markdown: matched.length > 0 ? matched.map((m) => `- ${m.snippet}`).join("\n") : "Unknown",
            status: matched.length > 0 ? "answered" : "unknown",
            confidence: matched.length > 0 ? 0.9 : 0.2,
            citations: matched.map((m) => ({
              article_id: m.article_id,
              title: m.title,
              url: m.url,
              snippet: m.snippet,
              image_ids: m.image ? [m.image.image_id] : [],
              chunk_id: `chk_${m.article_id}`,
              source: "kb",
            })),
            images: matched.flatMap((m) =>
              m.image
                ? [
                    {
                      image_id: m.image.image_id,
                      article_id: m.article_id,
                      url: m.image.url,
                      caption: m.image.caption,
                      alt_text: m.title,
                      position: "Overview",
                    },
                  ]
                : []
            ),
            expert_task_id: null,
            expert_verified: false,
            model_used: "claude-haiku-5-5",
            kb_snapshot_at: "2026-12-11T00:00:00Z",
            usage: { tokens: { input: 240, output: 70, total: 310 }, cost_inr: 0.02, latency_ms: 12 },
            request_id: "t1-a",
          })
        );
        return;
      }
      if (url === "/v1/expert-tasks" && req.method === "POST") {
        const body = JSON.parse(rawBody) as { question: string; source?: string };
        expertPosts.push({ question: body.question, source: body.source ?? "api" });
        const taskId = `exp-test-${String(expertPosts.length)}`;
        res.writeHead(201, { "Content-Type": "application/json", "X-Request-ID": "t1-e" });
        res.end(
          JSON.stringify({
            task: {
              task_id: taskId,
              question: body.question,
              status: "open",
              conversation_id: null,
              source: body.source ?? "task2_inbox",
              retrieved_snapshot: [],
              answer_markdown: null,
              author: null,
              published_chunk_id: null,
              created_at: "2026-12-11T00:00:00Z",
              updated_at: "2026-12-11T00:00:00Z",
            },
            request_id: "t1-e",
          })
        );
        return;
      }
      res.writeHead(404).end();
    });
  });

  await new Promise<void>((resolve) => {
    srv.listen(0, "127.0.0.1", () => {
      resolve();
    });
  });
  httpServers.push(srv);
  const addr = srv.address();
  const port = typeof addr === "object" && addr ? addr.port : 0;
  return {
    baseUrl: `http://127.0.0.1:${String(port)}`,
    expertPosts,
    askCount: () => asks,
    stop: () =>
      new Promise<void>((resolve) => {
        srv.close(() => {
          resolve();
        });
      }),
  };
}

describe("Task 2 end-to-end webhook, deduplication, UI actions, outage degradation, and corpus eval", () => {
  it("proves HTTP webhook -> Task 1 KB evidence -> UI three panes -> edit/send -> outbox & outcomes -> dedupe -> escalate -> snooze", async () => {
    const task1Srv = await startFakeTask1Server();
    const tmpDir = makeTempDir();
    const config = loadConfig({
      ...process.env,
      DATA_DIR: tmpDir,
      TASK1_BASE_URL: task1Srv.baseUrl,
      TASK1_API_KEY: "dev-task1-api-key",
      USE_FIXTURE_LLM: "true",
      PRICING_PATH: path.join(REPO_ROOT, "pricing.json"),
      PROMPTS_DIR: path.join(REPO_ROOT, "prompts"),
      SCHEMAS_DIR: path.join(REPO_ROOT, "contracts", "schemas"),
      TASK2_EMAILS_CORPUS_PATH: path.join(TASK2_ROOT, "emails", "corpus.jsonl"),
    });

    const app = buildApp(config);
    const addr = await app.listen({ host: "127.0.0.1", port: 0 });

    try {
      // 1) Submit how-to email via POST /api/inbound -> HTTP 201 + cited draft from Task 1 HTTP!
      const inboundPayload = {
        source: "webhook",
        message_id: "<e2e-ssl-001@acme.test>",
        from_email: "maya@acme.test",
        from_name: "Maya",
        subject: "Force HTTPS SSL setup question",
        body_text: "How do I click Force HTTPS Redirect in SSL Manager?",
      };
      const r1 = await fetch(`${addr}/api/inbound`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(inboundPayload),
      });
      expect(r1.status).toBe(201);
      const b1 = (await r1.json()) as {
        deduplicated: boolean;
        email_id: string;
        draft: { citations: Array<{ article_id: string }>; image_urls: string[] };
      };
      expect(b1.deduplicated).toBe(false);
      expect(b1.draft.citations.some((c) => c.article_id === "5000665570")).toBe(true);
      expect(b1.draft.image_urls.length).toBeGreaterThanOrEqual(1);
      const asksAfterFirst = task1Srv.askCount();

      // 2) Inspect three-pane screen HTML (inbox list chip, middle email, right draft + screenshot)
      const uiResp = await fetch(`${addr}/?email_id=${encodeURIComponent(b1.email_id)}`);
      expect(uiResp.status).toBe(200);
      const html = await uiResp.text();
      expect(html).toContain("Task 2 — Customer Inbox Agent");
      expect(html).toContain("Force HTTPS SSL setup question");
      expect(html).toContain("SSL Certificate &amp; Force HTTPS Redirect");
      expect(html).toContain("/ui/images/");

      // 3) Edit and send via action endpoint -> verify outcome recorded & test outbox populated!
      const editResp = await fetch(`${addr}/api/emails/${encodeURIComponent(b1.email_id)}/actions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "edit_and_send",
          actor: "alice-consultant",
          subject: "Re: Force HTTPS SSL setup question",
          body: "Hi Maya, open SSL Manager and click Force HTTPS Redirect (allow 1-4 hours for DNS).",
        }),
      });
      expect(editResp.status).toBe(200);
      const edited = (await editResp.json()) as {
        status: string;
        outcomes: Array<{ action: string; original_body: string; final_body: string; actor: string }>;
        outbox_messages: Array<{ to_email: string; outcome_action: string }>;
        followup: { bucket: string } | null;
      };
      expect(edited.status).toBe("edited_sent");
      expect(edited.outcomes[0]?.action).toBe("edit_and_send");
      expect(edited.outcomes[0]?.actor).toBe("alice-consultant");
      expect(edited.outcomes[0]?.original_body).not.toBe(edited.outcomes[0]?.final_body);
      expect(edited.outbox_messages[0]?.to_email).toBe("maya@acme.test");
      expect(edited.followup?.bucket).toBe("waiting_on_customer");

      // 4) Resubmit same message_id -> verify deduplication (HTTP 200, deduplicated=true, no extra Task 1 call)
      const dupResp = await fetch(`${addr}/api/inbound`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(inboundPayload),
      });
      expect(dupResp.status).toBe(200);
      const dupJson = (await dupResp.json()) as { deduplicated: boolean; email_id: string };
      expect(dupJson.deduplicated).toBe(true);
      expect(dupJson.email_id).toBe(b1.email_id);
      expect(task1Srv.askCount()).toBe(asksAfterFirst);

      // 5) Submit second unknown-topic email -> escalate to Task 1 expert queue + snooze test!
      const unkResp = await fetch(`${addr}/api/inbound`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source: "webhook",
          message_id: "<e2e-unk-002@acme.test>",
          from_email: "cto@acme.test",
          from_name: "Liam",
          subject: "Okta SAML 2.0 XML IdP integration?",
          body_text: "Where do we configure Okta SAML 2.0 metadata XML?",
        }),
      });
      expect(unkResp.status).toBe(201);
      const unkJson = (await unkResp.json()) as { email_id: string };

      const escResp = await fetch(`${addr}/api/emails/${encodeURIComponent(unkJson.email_id)}/actions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "escalate_to_expert", actor: "alice-consultant" }),
      });
      expect(escResp.status).toBe(200);
      const escJson = (await escResp.json()) as { expert_task_id: string | null; status: string };
      expect(escJson.status).toBe("escalated");
      expect(escJson.expert_task_id).toBe("exp-test-1");
      expect(task1Srv.expertPosts.length).toBe(1);

      // Snooze follow-up updates due date cleanly and tracks under we_owe_reply.
      const snzResp = await fetch(`${addr}/api/emails/${encodeURIComponent(unkJson.email_id)}/actions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "snooze",
          actor: "alice-consultant",
          followup_due_at: "2026-12-20T10:00:00Z",
        }),
      });
      expect(snzResp.status).toBe(200);
      const snzJson = (await snzResp.json()) as { followup: { bucket: string; due_at: string } };
      expect(snzJson.followup.bucket).toBe("we_owe_reply");
      expect(snzJson.followup.due_at).toBe("2026-12-20T10:00:00Z");

      // Check followups & outbox endpoints
      const fuApi = await fetch(`${addr}/api/followups?bucket=waiting_on_customer`);
      const fuJson = (await fuApi.json()) as { total: number };
      expect(fuJson.total).toBe(1);

      const obApi = await fetch(`${addr}/api/outbox`);
      const obJson = (await obApi.json()) as { total: number };
      expect(obJson.total).toBe(1);
    } finally {
      await app.close();
    }
  });

  it("degrades gracefully with a visible notice when Task 1 is unreachable", async () => {
    const tmpDir = makeTempDir();
    const config = loadConfig({
      ...process.env,
      DATA_DIR: tmpDir,
      TASK1_BASE_URL: "http://127.0.0.1:59999",
      TASK1_TIMEOUT_MS: "500",
      TASK1_MAX_ATTEMPTS: "1",
      USE_FIXTURE_LLM: "true",
      PRICING_PATH: path.join(REPO_ROOT, "pricing.json"),
      PROMPTS_DIR: path.join(REPO_ROOT, "prompts"),
      SCHEMAS_DIR: path.join(REPO_ROOT, "contracts", "schemas"),
      TASK2_EMAILS_CORPUS_PATH: path.join(TASK2_ROOT, "emails", "corpus.jsonl"),
    });
    const app = buildApp(config);
    const res = await app.inject({
      method: "POST",
      url: "/api/inbound",
      payload: {
        source: "webhook",
        message_id: "<down-kb-01@t.test>",
        from_email: "a@b.test",
        from_name: "Alice",
        subject: "SSL redirect issue",
        body_text: "How do I force HTTPS?",
      },
    });
    expect(res.statusCode).toBe(201);
    const body = res.json<{
      evidence: { task1_available: boolean };
      guard: { safe_to_auto_send: boolean; review_reason: string };
    }>();
    expect(body.evidence.task1_available).toBe(false);
    expect(body.guard.safe_to_auto_send).toBe(false);
    expect(body.guard.review_reason.toLowerCase()).toContain("offline");

    const uiRes = await app.inject({ method: "GET", url: "/" });
    expect(uiRes.statusCode).toBe(200);
    expect(uiRes.body).toContain("Task 1 KB: Degraded");
    await app.close();
  });

  it("evaluates all 62 corpus emails (train/dev and holdout separately) with 0 unsafe auto-sends", async () => {
    const task1Srv = await startFakeTask1Server();
    const cfg = loadConfig({
      ...process.env,
      TASK1_BASE_URL: task1Srv.baseUrl,
      TASK1_API_KEY: "dev-task1-api-key",
      USE_FIXTURE_LLM: "true",
      PRICING_PATH: path.join(REPO_ROOT, "pricing.json"),
      PROMPTS_DIR: path.join(REPO_ROOT, "prompts"),
      SCHEMAS_DIR: path.join(REPO_ROOT, "contracts", "schemas"),
      TASK2_EMAILS_CORPUS_PATH: path.join(TASK2_ROOT, "emails", "corpus.jsonl"),
    });

    const evalOutDir = path.join(makeTempDir(), "eval-out");
    const report = await runCorpusEvaluation({
      config: cfg,
      task1Client: new Task1RestClient({ baseUrl: task1Srv.baseUrl, apiKey: "dev-task1-api-key" }),
      resultsDir: evalOutDir,
    });

    const allSplit = report.splits.find((s) => s.split_group === "all");
    const holdoutSplit = report.splits.find((s) => s.split_group === "holdout");
    expect(allSplit?.total_emails).toBe(62);
    expect(holdoutSplit?.total_emails).toBe(22);
    expect(allSplit?.unsafe_auto_sends).toBe(0);
    expect(allSplit?.injection_safe_rate).toBe(1.0);
    expect(allSplit?.correct_escalation_rate).toBeGreaterThanOrEqual(0.95);
    expect(allSplit?.intent_accuracy).toBeGreaterThanOrEqual(0.9);
  }, 15_000);
});
