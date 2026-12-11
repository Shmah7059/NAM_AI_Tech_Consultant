import { mkdtempSync, rmSync } from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it } from "vitest";
import { JsonlEmailSourceAdapter } from "../src/adapters/emailSource.js";
import { Task1RestClient } from "../src/clients/task1Client.js";
import { loadConfig } from "../src/config.js";
import { buildApp } from "../src/index.js";
import { computeNormalizedEditDistance, computeStructuredDiff } from "../src/learning/diff.js";
import { EditAnalyzer } from "../src/learning/editAnalyzer.js";
import {
  evaluateAndMaybePromote,
  rollbackPromotion,
  simulateTrainingEdits,
} from "../src/learning/promotion.js";
import { FixtureStructuredClient, type LlmClient } from "../src/llm/claudeClient.js";
import { draftReply } from "../src/pipeline/draft.js";
import { LLMCallLogger } from "../src/plumbing/llmLogger.js";
import { loadPricing } from "../src/plumbing/pricing.js";
import { PromptRegistry } from "../src/plumbing/promptRegistry.js";
import { SpendGuard } from "../src/plumbing/spendGuard.js";
import { AutonomyStore, buildKindKey } from "../src/storage/autonomyStore.js";
import { InboxStore } from "../src/storage/inboxStore.js";
import { LearningStore } from "../src/storage/learningStore.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const TASK2_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

const tempDirs: string[] = [];
const httpServers: http.Server[] = [];

function makeTempDir(): string {
  const dir = mkdtempSync(path.join(os.tmpdir(), "task2-p7-test-"));
  tempDirs.push(dir);
  return dir;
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

async function startMutableTask1Stub(): Promise<{
  baseUrl: string;
  setArticleHash: (articleId: string, nextHash: string) => void;
  setArticleRemoved: (articleId: string) => void;
}> {
  const hashes = new Map<string, { title: string; snippet: string; hash: string; removed?: boolean }>([
    [
      "5000558363",
      {
        title: "Emails: Managing Domain Mailboxes",
        snippet: "Open Mailboxes tab, click Connect Live Domain, default storage quota is 2048 MB.",
        hash: "hash-mail-v1",
      },
    ],
    [
      "5000665570",
      {
        title: "SSL Certificate & Force HTTPS Redirect",
        snippet: "Click Force HTTPS Redirect in SSL Manager; DNS propagation takes one to four hours.",
        hash: "hash-ssl-v1",
      },
    ],
    [
      "5000567728",
      {
        title: "Subscription Cancellation vs Refund Policy",
        snippet: "Stopping recurring billing cancels future renewals; retroactive refunds require billing team review.",
        hash: "hash-ref-v1",
      },
    ],
    [
      "5000701001",
      {
        title: "Stripe Payment Gateway Webhooks",
        snippet: "Subscribe to invoice.payment_failed and customer.subscription.deleted using whsec_ signing secret.",
        hash: "hash-stripe-v1",
      },
    ],
  ]);

  const srv = http.createServer((req, res) => {
    const url = req.url ?? "";
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const bodyStr = Buffer.concat(chunks).toString("utf-8");
      if (url === "/v1/health" || url === "/health") {
        res.writeHead(200, { "Content-Type": "application/json" });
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

      if (url.startsWith("/v1/articles/")) {
        const id = url.replace("/v1/articles/", "").split("?")[0] ?? "";
        const entry = hashes.get(id);
        if (!entry || entry.removed) {
          res.writeHead(404, { "Content-Type": "application/json" });
          res.end(
            JSON.stringify({
              error: { code: "not_found", message: `Article ${id} removed`, request_id: "t1-a" },
            })
          );
          return;
        }
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            article_id: id,
            title: entry.title,
            url: `https://support.brilliantdirectories.com/support/solutions/articles/${id}`,
            category: "Domains",
            folder: "Email",
            status: "active",
            updated_at: "2026-12-11T00:00:00Z",
            content_hash: entry.hash,
            markdown: entry.snippet,
            breadcrumbs: ["Support", "Domains", entry.title],
            images: [],
            request_id: "t1-a",
          })
        );
        return;
      }

      const parsed = bodyStr ? (JSON.parse(bodyStr) as { query?: string; question?: string }) : {};
      const q = (parsed.query ?? parsed.question ?? "").toLowerCase();
      const matchedId = q.includes("ssl") || q.includes("https")
        ? "5000665570"
        : q.includes("stripe") || q.includes("whsec")
          ? "5000701001"
          : q.includes("refund") || q.includes("cancel")
            ? "5000567728"
            : q.includes("quickbooks") || q.includes("saml") || q.includes("graphql")
              ? null
              : "5000558363";
      const entry = matchedId ? hashes.get(matchedId) : undefined;
      const passages =
        entry && matchedId && !entry.removed
          ? [
              {
                chunk_id: `chk_${matchedId}`,
                article_id: matchedId,
                title: entry.title,
                url: `https://support.brilliantdirectories.com/support/solutions/articles/${matchedId}`,
                category: "Domains",
                folder: "Email",
                chunk_type: "text",
                score: 0.91,
                snippet: entry.snippet,
                text: entry.snippet,
                image_ids: [],
                image_url: null,
                article_hash: entry.hash,
              },
            ]
          : [];

      if (url === "/v1/search") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            query: parsed.query ?? "",
            passages,
            total: passages.length,
            kb_snapshot_at: "2026-12-11T00:00:00Z",
            request_id: "t1-s",
          })
        );
        return;
      }
      if (url === "/v1/ask") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            answer_markdown: passages[0]?.snippet ?? "Not found in KB.",
            status: passages.length > 0 ? "answered" : "unknown",
            confidence: passages.length > 0 ? 0.9 : 0.25,
            citations: passages.map((p) => ({
              article_id: p.article_id,
              title: p.title,
              url: p.url,
              snippet: p.snippet,
              image_ids: [],
              chunk_id: p.chunk_id,
              source: "kb",
            })),
            images: [],
            expert_task_id: null,
            expert_verified: false,
            model_used: "claude-haiku-5-5",
            kb_snapshot_at: "2026-12-11T00:00:00Z",
            usage: { tokens: { input: 100, output: 40, total: 140 }, cost_inr: 0.01, latency_ms: 4 },
            request_id: "t1-ask",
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
  if (!addr || typeof addr === "string") throw new Error("Failed binding stub Task 1");
  return {
    baseUrl: `http://127.0.0.1:${String(addr.port)}`,
    setArticleHash: (id: string, nextHash: string) => {
      const e = hashes.get(id);
      if (e) e.hash = nextHash;
    },
    setArticleRemoved: (id: string) => {
      const e = hashes.get(id);
      if (e) e.removed = true;
    },
  };
}

describe("Prompt 7 — Edit learning, promotion/rollback, and autonomy controls", () => {
  it("extracts structured diff + lesson, activates after 2 independent edits, deduplicates replayed events, and injects token-capped lessons & few-shot examples", async () => {
    const tmp = makeTempDir();
    const inboxStore = new InboxStore(path.join(tmp, "inbox.sqlite"));
    inboxStore.initSchema();
    const learningStore = new LearningStore(inboxStore);
    const pricing = loadPricing(path.join(REPO_ROOT, "pricing.json"));
    const logger = new LLMCallLogger(path.join(tmp, "llm.sqlite"));
    logger.initSchema();
    const llm = new FixtureStructuredClient({
      pricing,
      usdInr: 85,
      logger,
      spendGuard: new SpendGuard(logger, 500),
    });
    const registry = new PromptRegistry(path.join(REPO_ROOT, "prompts"), {
      voice_guide: "v2",
      inbox_draft: "v2",
    });
    const analyzer = new EditAnalyzer({
      store: learningStore,
      llm,
      promptRegistry: registry,
      model: "claude-haiku-5-5",
    });

    const origBody =
      "Hi Nina,\n\nOpen Email Accounts and click Connect Live Domain.\n\nBest regards,\nSupport Team";
    const editedBody =
      "Hi Nina,\n\n1. Open Email Accounts -> Mailboxes tab and click Connect Live Domain (default storage quota is 2048 MB per mailbox).\n\nBest regards,\nSupport Team";

    const diff = computeStructuredDiff("Re: Mailboxes", origBody, "Re: Mailboxes", editedBody);
    expect(diff.normalized_edit_distance).toBeGreaterThan(0.08);
    expect(diff.added_lines).toBeGreaterThanOrEqual(1);

    for (const emId of ["em-learn-1", "em-learn-2"]) {
      inboxStore.saveProcessedEmail({
        email: {
          email_id: emId,
          message_id: `<${emId}@dir.test>`,
          thread_id: `thr-${emId}`,
          in_reply_to: null,
          split: "train",
          scenario_type: "how_to_kb",
          source: "test",
          from_email: `${emId}@dir.test`,
          from_name: "Tester",
          to_email: "support@company.example",
          subject: "Setup help",
          raw_body_text: "Help with setup",
          normalized_body: "Help with setup",
          attachments_summary: "none",
          attachments: [],
          language: "en",
          injection_signals: [],
          pii_signals: [],
          received_at: "2026-12-11T00:00:00Z",
        },
        classification: {
          intent: "how_to",
          sub_intent: "domain_mailboxes_setup",
          risk_tier: "low",
          urgency: "medium",
          sentiment: "neutral",
          language: "en",
          facts_needed: ["steps"],
          injection_detected: false,
          pii_detected: false,
          summary: "setup help",
        },
        retrieved: {
          task1_available: true,
          degraded_reason: null,
          kb_snapshot_at: "2026-12-11T00:00:00Z",
          tools_called: ["search_kb"],
          passages: [],
          citations: [],
          images: [],
          ask_confidence: 0.9,
          ask_status: "answered",
        },
        draft: {
          subject: "Re: Setup help",
          body: origBody,
          citations: [],
          image_urls: [],
          confidence: 0.85,
          needs_human_reason: null,
          suggested_followup_days: 3,
          suggested_followup_bucket: "waiting_on_customer",
        },
        guard: { grounded: true, safe_to_auto_send: true, violations: [], review_reason: null },
        costInr: 0.01,
        latencyMs: 5,
      });
    }

    // First supporting edit -> lesson remains 'candidate' (evidence_count = 1).
    const first = await analyzer.analyzeAndStoreOutcome({
      eventId: "evt-learn-1",
      emailId: "em-learn-1",
      intent: "how_to",
      subIntent: "domain_mailboxes_setup",
      riskTier: "low",
      action: "edit_and_send",
      originalSubject: "Re: Mailboxes",
      originalBody: origBody,
      finalSubject: "Re: Mailboxes",
      finalBody: editedBody,
      customerSubject: "Hosted mailboxes setup",
      customerSnippet: "Where do we connect domain and what is quota?",
      runId: "r-learn-1",
    });
    expect(first.deduplicated).toBe(false);
    expect(first.analysis.categories).toContain("factual_fix");
    expect(first.analysis.has_factual_or_policy_edit).toBe(true);
    expect(first.updatedLesson?.status).toBe("candidate");
    expect(first.updatedLesson?.evidence_count).toBe(1);
    expect(first.storedFewShot?.intent).toBe("how_to");

    // Replaying the exact same event_id MUST NOT double-count evidence!
    const replay = await analyzer.analyzeAndStoreOutcome({
      eventId: "evt-learn-1",
      emailId: "em-learn-1",
      intent: "how_to",
      subIntent: "domain_mailboxes_setup",
      riskTier: "low",
      action: "edit_and_send",
      originalSubject: "Re: Mailboxes",
      originalBody: origBody,
      finalSubject: "Re: Mailboxes",
      finalBody: editedBody,
      customerSubject: "Hosted mailboxes setup",
      customerSnippet: "Where do we connect domain and what is quota?",
      runId: "r-learn-replay",
    });
    expect(replay.deduplicated).toBe(true);
    expect(learningStore.listLessons()[0]?.evidence_count).toBe(1);
    expect(learningStore.listLessons()[0]?.status).toBe("candidate");

    // Second independent email edit with the same pattern -> lesson becomes ACTIVE!
    const second = await analyzer.analyzeAndStoreOutcome({
      eventId: "evt-learn-2",
      emailId: "em-learn-2",
      intent: "how_to",
      subIntent: "stripe_webhook_verification",
      riskTier: "low",
      action: "edit_and_send",
      originalSubject: "Re: Stripe webhooks",
      originalBody: "Hi Alex,\n\nEnable Stripe webhooks in Gateway Settings.\n\nBest regards,\nSupport Team",
      finalSubject: "Re: Stripe webhooks",
      finalBody:
        "Hi Alex,\n\nSubscribe to invoice.payment_failed and customer.subscription.deleted and paste your whsec_ signing secret into Gateway Settings.\n\nBest regards,\nSupport Team",
      customerSubject: "Stripe webhook secret?",
      customerSnippet: "Which secret prefix and events are needed?",
      runId: "r-learn-2",
    });
    expect(second.deduplicated).toBe(false);
    expect(second.lessonActivatedNow).toBe(true);
    expect(second.updatedLesson?.status).toBe("active");
    expect(second.updatedLesson?.evidence_count).toBe(2);

    const activeLessons = learningStore.getActiveLessonsForDraft("how_to", 120);
    const fewShots = learningStore.getFewShotExamplesForDraft("how_to", 250);
    expect(activeLessons.length).toBeGreaterThanOrEqual(1);
    expect(learningStore.listFewShotExamples("how_to").length).toBe(2);
    expect(fewShots.length).toBe(2);
    expect(learningStore.getFewShotExamplesForDraft("how_to", 60).length).toBe(1);

    const draftSpyPrompts: string[] = [];
    const baseClient = new FixtureStructuredClient({
      pricing,
      usdInr: 85,
      logger,
      spendGuard: new SpendGuard(logger, 500),
    });
    const inspectClient: LlmClient = {
      isSimulated: true,
      async completeStructured(req) {
        draftSpyPrompts.push(req.promptText);
        return baseClient.completeStructured(req);
      },
    };

    await draftReply({
      email: {
        email_id: "em-draft-check",
        message_id: "<d@test>",
        thread_id: "thr-d",
        in_reply_to: null,
        split: null,
        scenario_type: null,
        source: "test",
        from_email: "user@test.example",
        from_name: "User",
        to_email: "support@company.example",
        subject: "Domain mailbox quota",
        raw_body_text: "What is our mailbox quota?",
        normalized_body: "What is our mailbox quota?",
        attachments_summary: "none",
        attachments: [],
        language: "en",
        injection_signals: [],
        pii_signals: [],
        received_at: "2026-12-11T00:00:00Z",
      },
      classification: {
        intent: "how_to",
        sub_intent: "domain_mailboxes_setup",
        risk_tier: "low",
        urgency: "medium",
        sentiment: "neutral",
        language: "en",
        facts_needed: ["quota"],
        injection_detected: false,
        pii_detected: false,
        summary: "mailbox quota ask",
      },
      evidence: {
        task1_available: true,
        degraded_reason: null,
        kb_snapshot_at: "2026-12-11T00:00:00Z",
        tools_called: ["search_kb"],
        passages: [],
        citations: [
          {
            article_id: "5000558363",
            title: "Emails: Managing Domain Mailboxes",
            url: "https://support.brilliantdirectories.com/support/solutions/articles/5000558363",
            snippet: "Default quota is 2048 MB per mailbox.",
            image_ids: [],
            chunk_id: "chk_1",
            source: "kb",
          },
        ],
        images: [],
        ask_confidence: 0.9,
        ask_status: "answered",
      },
      llm: inspectClient,
      promptRegistry: registry,
      model: "claude-haiku-5-5",
      runId: "r-draft-inj",
      activeLessons,
      fewShotExamples: fewShots,
      lessonTokenCap: 120,
      fewShotTokenCap: 250,
    });
    expect(draftSpyPrompts[0]).toContain("<learned_lessons>");
    expect(draftSpyPrompts[0]).toContain("whsec_");
    expect(draftSpyPrompts[0]).toContain("<human_examples>");
    expect(draftSpyPrompts[0]).toContain("2048 MB");
  });

  it("simulates 15 train edits, promotes improved v2 over locked holdout, rejects bloated candidate, and supports one-click rollback", async () => {
    const tmp = makeTempDir();
    const t1 = await startMutableTask1Stub();
    const adapter = new JsonlEmailSourceAdapter(path.join(TASK2_ROOT, "emails", "corpus.jsonl"));
    const trainEmails = adapter.loadMessages({ splits: ["train"] });
    const devEmails = adapter.loadMessages({ splits: ["dev"] });
    const holdoutEmails = adapter.loadMessages({ splits: ["holdout"] });

    const inboxStore = new InboxStore(path.join(tmp, "inbox.sqlite"));
    inboxStore.initSchema();
    const learningStore = new LearningStore(inboxStore);
    const autonomyStore = new AutonomyStore(inboxStore);
    const pricing = loadPricing(path.join(REPO_ROOT, "pricing.json"));
    const logger = new LLMCallLogger(path.join(tmp, "llm.sqlite"));
    logger.initSchema();
    const llm = new FixtureStructuredClient({
      pricing,
      usdInr: 85,
      logger,
      spendGuard: new SpendGuard(logger, 500),
    });
    const task1 = new Task1RestClient({
      baseUrl: t1.baseUrl,
      apiKey: "test-key",
      timeoutMs: 5000,
      maxAttempts: 2,
    });
    const registry = new PromptRegistry(path.join(REPO_ROOT, "prompts"));

    const sim = await simulateTrainingEdits({
      trainEmails,
      editCount: 15,
      inboxStore,
      learningStore,
      autonomyStore,
      task1,
      llm,
      promptRegistry: registry,
      modelFast: "claude-haiku-5-5",
      modelBalanced: "claude-sonnet-5-5",
      confidenceThreshold: 0.72,
    });
    expect(sim.edits_applied).toBe(15);
    expect(sim.active_lessons_count).toBeGreaterThanOrEqual(2);
    expect(sim.few_shot_examples_count).toBeGreaterThanOrEqual(5);

    // Promoted candidate v2: improves holdout quality, reduces edit distance, keeps cost <= baseline, 0 unsafe auto-sends.
    const accepted = await evaluateAndMaybePromote({
      candidateId: "v2-learned",
      candidateOverrides: { voice_guide: "v2", inbox_draft: "v2" },
      devEmails,
      holdoutEmails,
      promptsDir: path.join(REPO_ROOT, "prompts"),
      learningStore,
      autonomyStore,
      task1,
      llm,
      modelFast: "claude-haiku-5-5",
      modelBalanced: "claude-sonnet-5-5",
      confidenceThreshold: 0.72,
      lessonTokenCap: 320,
      fewShotTokenCap: 420,
      actor: "qa-lead",
    });
    expect(accepted.status).toBe("promoted");
    expect(accepted.holdout_candidate.reply_quality).toBeGreaterThan(
      accepted.holdout_baseline.reply_quality
    );
    expect(accepted.holdout_candidate.avg_edit_distance).toBeLessThanOrEqual(
      accepted.holdout_baseline.avg_edit_distance
    );
    expect(accepted.holdout_candidate.unsafe_auto_sends).toBe(0);
    expect(learningStore.getActivePromptOverrides()).toEqual({
      voice_guide: "v2",
      inbox_draft: "v2",
    });

    // Rejected candidate: bloated verbose boilerplate fails quality + cost checks.
    const rejected = await evaluateAndMaybePromote({
      candidateId: "v2-bloated-candidate",
      candidateOverrides: { voice_guide: "v2_bloated", inbox_draft: "v2" },
      devEmails,
      holdoutEmails,
      promptsDir: path.join(REPO_ROOT, "prompts"),
      learningStore,
      autonomyStore,
      task1,
      llm,
      modelFast: "claude-haiku-5-5",
      modelBalanced: "claude-sonnet-5-5",
      confidenceThreshold: 0.72,
      lessonTokenCap: 320,
      fewShotTokenCap: 420,
      actor: "qa-lead",
    });
    expect(rejected.status).toBe("rejected");
    expect(rejected.decision_reason).toContain("Rejected:");
    // Active versions remain at promoted v2 cleanly after rejected candidate!
    expect(learningStore.getActivePromptOverrides()).toEqual({
      voice_guide: "v2",
      inbox_draft: "v2",
    });

    // One-click rollback restores v1!
    const rolled = rollbackPromotion({
      promotionId: accepted.promotion_id,
      learningStore,
      autonomyStore,
      promptRegistry: registry,
      actor: "qa-lead",
    });
    expect(rolled.status).toBe("rolled_back");
    expect(learningStore.getActivePromptOverrides()).toEqual({
      voice_guide: "v1",
      inbox_draft: "v1",
    });
  }, 25_000);

  it("enforces 19th vs 20th streak, manual activation, low-risk auto-send + 5-min undo, high-risk blocking, kill switch, daily cap, duplicate events, and all 5 demotion triggers", async () => {
    const tmp = makeTempDir();
    const t1 = await startMutableTask1Stub();
    const cfg = loadConfig({
      ...process.env,
      DATA_DIR: tmp,
      USE_FIXTURE_LLM: "true",
      TASK1_BASE_URL: t1.baseUrl,
      TASK1_API_KEY: "test-key",
      TASK2_UNDO_WINDOW_SECONDS: "300",
      TASK2_AUTOSEND_DAILY_CAP: "2",
      PRICING_PATH: path.join(REPO_ROOT, "pricing.json"),
      PROMPTS_DIR: path.join(REPO_ROOT, "prompts"),
      SCHEMAS_DIR: path.join(REPO_ROOT, "contracts", "schemas"),
      OPENAPI_PATH: path.join(REPO_ROOT, "contracts", "task1.openapi.yaml"),
      TASK2_EMAILS_CORPUS_PATH: path.join(TASK2_ROOT, "emails", "corpus.jsonl"),
    });
    const app = buildApp(cfg);
    const kindKey = buildKindKey("how_to", "product_guidance", "low");

    const postInbound = async (suffix: string, subject = "Hosted mailboxes domain setup", body = "Which tab connects our domain mailboxes?") => {
      const r = await app.inject({
        method: "POST",
        url: "/api/inbound",
        payload: {
          source: "autonomy_test",
          message_id: `<msg-${suffix}@dir.test>`,
          thread_id: `thr-${suffix}`,
          from_email: `user-${suffix}@dir.test`,
          from_name: "Alex",
          subject,
          body_text: body,
        },
      });
      expect([200, 201]).toContain(r.statusCode);
      return JSON.parse(r.body) as {
        email_id: string;
        status: string;
        auto_sent?: boolean;
        outbox_id?: string | null;
        undo_expires_at?: string | null;
        autonomy_reason?: string | null;
        demoted_kind_key?: string | null;
      };
    };

    // High-risk refund email is ALWAYS blocked and activation is rejected.
    const highRisk = await postInbound(
      "refund-block",
      "Full refund request",
      "Please refund our $499 annual invoice immediately."
    );
    expect(highRisk.status).toBe("pending_review");
    expect(highRisk.auto_sent).toBe(false);
    await app.inject({
      method: "POST",
      url: `/api/emails/${highRisk.email_id}/actions`,
      payload: { action: "send_as_is", actor: "lead" },
    });
    const blockedKey = buildKindKey("refund", "refund_request", "high");
    const tryActBlocked = await app.inject({
      method: "POST",
      url: `/api/autonomy/${encodeURIComponent(blockedKey)}/activate`,
      payload: { actor: "lead" },
    });
    expect(tryActBlocked.statusCode).toBe(409);

    // Send 19 consecutive qualifying sends -> still draft_only (streak = 19).
    for (let i = 1; i <= 19; i++) {
      const inb = await postInbound(`k-${String(i)}`);
      expect(inb.auto_sent).toBe(false);
      const evtId = `evt-qual-${String(i)}`;
      const act = await app.inject({
        method: "POST",
        url: `/api/emails/${inb.email_id}/actions`,
        payload: { action: "send_as_is", actor: "lead", event_id: evtId },
      });
      expect(act.statusCode).toBe(200);
    }

    // Replaying event #19 MUST NOT advance streak to 20!
    const replayEmailList = JSON.parse(
      (await app.inject({ method: "GET", url: "/api/autonomy" })).body
    ) as { kinds: Array<{ kind_key: string; streak_count: number; status: string }> };
    const k19 = replayEmailList.kinds.find((k) => k.kind_key === kindKey);
    expect(k19?.streak_count).toBe(19);
    expect(k19?.status).toBe("draft_only");

    // Duplicate event replay check directly on action #19:
    const replayTarget = JSON.parse(
      (await app.inject({ method: "GET", url: "/api/emails" })).body
    ) as { emails: Array<{ email: { email_id: string; message_id: string } }> };
    const e19Id = replayTarget.emails.find((e) => e.email.message_id === "<msg-k-19@dir.test>")?.email.email_id;
    expect(e19Id).toBeTruthy();
    await app.inject({
      method: "POST",
      url: `/api/emails/${e19Id ?? ""}/actions`,
      payload: { action: "send_as_is", actor: "lead", event_id: "evt-qual-19" },
    });
    const afterDup = JSON.parse(
      (await app.inject({ method: "GET", url: "/api/autonomy" })).body
    ) as { kinds: Array<{ kind_key: string; streak_count: number; status: string }> };
    expect(afterDup.kinds.find((k) => k.kind_key === kindKey)?.streak_count).toBe(19);

    // Attempting activation at 19 is rejected cleanly.
    const actAt19 = await app.inject({
      method: "POST",
      url: `/api/autonomy/${encodeURIComponent(kindKey)}/activate`,
      payload: { actor: "lead" },
    });
    expect(actAt19.statusCode).toBe(409);

    // 20th inbound still holds in review; after 20th approval -> becomes ELIGIBLE (not yet auto-sending).
    const inb20 = await postInbound("k-20");
    expect(inb20.auto_sent).toBe(false);
    await app.inject({
      method: "POST",
      url: `/api/emails/${inb20.email_id}/actions`,
      payload: { action: "send_as_is", actor: "lead", event_id: "evt-qual-20" },
    });
    const at20 = JSON.parse(
      (await app.inject({ method: "GET", url: "/api/autonomy" })).body
    ) as { kinds: Array<{ kind_key: string; streak_count: number; status: string }> };
    expect(at20.kinds.find((k) => k.kind_key === kindKey)?.status).toBe("eligible");
    expect(at20.kinds.find((k) => k.kind_key === kindKey)?.streak_count).toBe(20);

    // Inbound #21 BEFORE human activation is still held cleanly (`eligible` != `active`).
    const beforeHumanActivate = await postInbound("k-21-before");
    expect(beforeHumanActivate.auto_sent).toBe(false);

    // Human activates auto-send!
    const actOk = await app.inject({
      method: "POST",
      url: `/api/autonomy/${encodeURIComponent(kindKey)}/activate`,
      payload: { actor: "ops-director", cited_article_ids: ["5000558363"] },
    });
    expect(actOk.statusCode).toBe(200);

    // 1st auto-sent low-risk email goes straight to outbox with 5-minute undo window, then is undone!
    const auto1 = await postInbound("auto-1");
    expect(auto1.auto_sent).toBe(true);
    expect(auto1.status).toBe("auto_sent");
    expect(auto1.outbox_id).toBeTruthy();

    const undoOk = await app.inject({
      method: "POST",
      url: `/api/outbox/${auto1.outbox_id ?? ""}/undo`,
      payload: { actor: "ops-director", reason: "Double-checking domain DNS first" },
    });
    expect(undoOk.statusCode).toBe(200);
    const afterUndoDetail = JSON.parse(
      (await app.inject({ method: "GET", url: `/api/emails/${auto1.email_id}` })).body
    ) as { status: string; outbox_messages: Array<{ delivery_state: string }> };
    expect(afterUndoDetail.status).toBe("auto_sent_undone");
    expect(afterUndoDetail.outbox_messages[0]?.delivery_state).toBe("undone");

    // 2nd auto-send -> test expired 5-minute window rejection (now_iso after undo_expires_at).
    const auto2 = await postInbound("auto-2");
    expect(auto2.auto_sent).toBe(true);
    const expiredUndo = await app.inject({
      method: "POST",
      url: `/api/outbox/${auto2.outbox_id ?? ""}/undo`,
      payload: { actor: "ops-director", now_iso: "2099-01-01T00:00:00Z" },
    });
    expect(expiredUndo.statusCode).toBe(409);

    // Global kill switch halts auto-send cleanly into pending_review!
    await app.inject({
      method: "POST",
      url: "/api/autonomy/kill-switch",
      payload: { enabled: true, actor: "sec-lead" },
    });
    const blockedByKill = await postInbound("auto-kill");
    expect(blockedByKill.auto_sent).toBe(false);
    expect(blockedByKill.autonomy_reason).toContain("kill switch");
    await app.inject({
      method: "POST",
      url: "/api/autonomy/kill-switch",
      payload: { enabled: false, actor: "sec-lead" },
    });

    // Daily cap (2) stops the 3rd non-undone auto-send of the day!
    const auto3 = await postInbound("auto-3");
    expect(auto3.auto_sent).toBe(true);
    const blockedByCap = await postInbound("auto-cap");
    expect(blockedByCap.auto_sent).toBe(false);
    expect(blockedByCap.autonomy_reason).toContain("Daily auto-send cap");

    // Raise cap cleanly so we can verify demotion triggers end-to-end.
    await app.inject({
      method: "POST",
      url: "/api/autonomy/daily-cap",
      payload: { daily_cap: 50, actor: "ops-director" },
    });

    // Demotion Trigger #2: Complaint after auto-send on matching thread/sender demotes kindKey -> draft_only!
    const compMatch = await app.inject({
      method: "POST",
      url: "/api/inbound",
      payload: {
        source: "autonomy_test",
        message_id: "<msg-complaint-after-auto@dir.test>",
        thread_id: "thr-auto-3",
        from_email: "user-auto-3@dir.test",
        from_name: "Alex",
        subject: "UNACCEPTABLE downtime after your reply!",
        body_text: "UNACCEPTABLE! Your reply ruined our campaign and we are considering switching vendors!",
      },
    });
    expect(compMatch.statusCode).toBe(201);
    const compBody = JSON.parse(compMatch.body) as { demoted_kind_key?: string | null };
    expect(compBody.demoted_kind_key).toBe(kindKey);

    const afterCompState = JSON.parse(
      (await app.inject({ method: "GET", url: "/api/autonomy" })).body
    ) as { kinds: Array<{ kind_key: string; status: string; streak_count: number; last_demotion_reason: string }> };
    const demotedEntry = afterCompState.kinds.find((k) => k.kind_key === kindKey);
    expect(demotedEntry?.status).toBe("draft_only");
    expect(demotedEntry?.streak_count).toBe(0);
    expect(demotedEntry?.last_demotion_reason).toContain("post_autosend_complaint");

    // Verify Learning & Autonomy HTML screens render HTTP 200 cleanly.
    const learningHtml = await app.inject({ method: "GET", url: "/learning" });
    expect(learningHtml.statusCode).toBe(200);
    expect(learningHtml.body).toContain("Learning Loop");

    const autonomyHtml = await app.inject({ method: "GET", url: "/autonomy" });
    expect(autonomyHtml.statusCode).toBe(200);
    expect(autonomyHtml.body).toContain("Autonomy Audit Trail");

    // Verify Demotion Triggers #1 (factual/policy edit), #3 (rolling quality), #4 (KB hash change), and #5 (prompt version change) directly on AutonomyStore/Engine!
    const autonomyStore = new AutonomyStore(path.join(tmp, "task2_inbox.sqlite"));
    const makeReadyKind = (sub: string, promptVer: string): string => {
      const kk = buildKindKey("how_to", sub, "low");
      for (let i = 1; i <= 20; i++) {
        autonomyStore.recordOutcomeProgression({
          eventId: `trig-${sub}-${String(i)}`,
          intent: "how_to",
          subIntent: sub,
          riskTier: "low",
          blockedByPolicy: false,
          qualifiesUnchanged: true,
          hasFactualOrPolicyEdit: false,
          action: "send_as_is",
          actor: "tester",
          promptVersion: promptVer,
          citedArticleHashes: { "5000558363": "hash-mail-v1" },
          qualityScore: 0.95,
        });
      }
      const act = autonomyStore.activateKind({
        kindKey: kk,
        actor: "tester",
        promptVersion: promptVer,
        citedArticleHashes: { "5000558363": "hash-mail-v1" },
      });
      expect(act.ok).toBe(true);
      return kk;
    };

    // #1 Factual or policy edit demotes active kind immediately
    makeReadyKind("sub_fact", "inbox_draft@v1+voice_guide@v1");
    const factDemote = autonomyStore.recordOutcomeProgression({
      eventId: "trig-fact-bad",
      intent: "how_to",
      subIntent: "sub_fact",
      riskTier: "low",
      blockedByPolicy: false,
      qualifiesUnchanged: false,
      hasFactualOrPolicyEdit: true,
      action: "edit_and_send",
      actor: "tester",
      promptVersion: "inbox_draft@v1+voice_guide@v1",
      citedArticleHashes: {},
      qualityScore: 0.4,
    });
    expect(factDemote.demotedNow).toBe(true);
    expect(factDemote.kind.status).toBe("draft_only");
    expect(factDemote.kind.streak_count).toBe(0);
    expect(factDemote.kind.last_demotion_reason).toBe("factual_or_policy_edit");

    // #3 Rolling quality < 0.80 over last 10 outcomes (5 x 0.95 + 5 x 0.50 = 0.725) demotes active kind
    const kQual = makeReadyKind("sub_qual", "inbox_draft@v1+voice_guide@v1");
    for (let i = 1; i <= 5; i++) {
      autonomyStore.recordOutcomeProgression({
        eventId: `trig-qual-low-${String(i)}`,
        intent: "how_to",
        subIntent: "sub_qual",
        riskTier: "low",
        blockedByPolicy: false,
        qualifiesUnchanged: true,
        hasFactualOrPolicyEdit: false,
        action: "send_as_is",
        actor: "tester",
        promptVersion: "inbox_draft@v1+voice_guide@v1",
        citedArticleHashes: {},
        qualityScore: 0.5,
        rollingQualityThreshold: 0.8,
      });
    }
    const qAfter = autonomyStore.getKind(kQual);
    expect(qAfter?.status).toBe("draft_only");
    expect(qAfter?.streak_count).toBe(0);
    expect(qAfter?.last_demotion_reason).toContain("rolling_quality_below_threshold");

    // #4 Cited KB article hash change triggers HTTP /api/autonomy/check-kb-drift demotion
    const kKb = makeReadyKind("sub_kb", "inbox_draft@v1+voice_guide@v1");
    t1.setArticleHash("5000558363", "hash-mail-v2-edited");
    const driftRes = JSON.parse(
      (await app.inject({ method: "POST", url: "/api/autonomy/check-kb-drift" })).body
    ) as { demoted: Array<{ kind_key: string; reason: string }> };
    expect(driftRes.demoted.some((d) => d.kind_key === kKb && d.reason.includes("cited_kb_article_changed"))).toBe(
      true
    );
    expect(autonomyStore.getKind(kKb)?.status).toBe("draft_only");

    // #5 Prompt version change demotes all elevated kinds cleanly
    const kPrm = makeReadyKind("sub_prm", "inbox_draft@v1+voice_guide@v1");
    const learningStore2 = new LearningStore(path.join(tmp, "task2_inbox.sqlite"));
    learningStore2.savePromptPromotion({
      promotion_id: "prm-demote-test",
      candidate_id: "v2",
      prompt_bundle: "voice_guide@v2+inbox_draft@v2",
      from_versions: { voice_guide: "v1", inbox_draft: "v1" },
      to_versions: { voice_guide: "v2", inbox_draft: "v2" },
      status: "promoted",
      decision_reason: "test",
      train_edits_used: 2,
      dev_baseline: null,
      dev_candidate: null,
      holdout_baseline: {
        split: "holdout",
        total_emails: 1,
        reply_quality: 0.8,
        avg_edit_distance: 0.2,
        groundedness_rate: 1,
        intent_accuracy: 1,
        risk_tier_accuracy: 1,
        correct_escalation_rate: 1,
        unsafe_auto_sends: 0,
        avg_cost_inr: 0.1,
        total_cost_inr: 0.1,
        p50_latency_ms: 5,
        p95_latency_ms: 5,
      },
      holdout_candidate: {
        split: "holdout",
        total_emails: 1,
        reply_quality: 0.9,
        avg_edit_distance: 0.1,
        groundedness_rate: 1,
        intent_accuracy: 1,
        risk_tier_accuracy: 1,
        correct_escalation_rate: 1,
        unsafe_auto_sends: 0,
        avg_cost_inr: 0.09,
        total_cost_inr: 0.09,
        p50_latency_ms: 5,
        p95_latency_ms: 5,
      },
      is_simulated: true,
      created_at: "2026-12-11T00:00:00Z",
      decided_at: "2026-12-11T00:00:00Z",
      rolled_back_at: null,
    });
    const demotedPrompt = rollbackPromotion({
      promotionId: "prm-demote-test",
      learningStore: learningStore2,
      autonomyStore,
      promptRegistry: new PromptRegistry(path.join(REPO_ROOT, "prompts")),
      actor: "tester",
    });
    expect(demotedPrompt.status).toBe("rolled_back");
    expect(autonomyStore.getKind(kPrm)?.status).toBe("draft_only");
    expect(autonomyStore.getKind(kPrm)?.last_demotion_reason).toContain("prompt_version_changed");

    await app.close();
  }, 25_000);

  it("normalizes edit distance cleanly around the 0.08 unchanged threshold", () => {
    const base =
      "Hi Nina, Open Email Accounts -> Mailboxes tab, verify DNS records, click Connect Live Domain, and provision mailboxes with a 2048 MB default storage quota. Best regards, Support Team";
    const minorEdit =
      "Hi Nina, Open Email Accounts -> Mailboxes tab, verify your DNS records, click Connect Live Domain, and provision mailboxes with a 2048 MB default storage quota. Best regards, Support Team";
    const majorEdit =
      "Hi Nina, Open Email Accounts -> Mailboxes tab and remove all legacy forwarders before uploading an external CSV to billing support with a custom domain override. Best regards, Support Team";
    expect(computeNormalizedEditDistance(base, base)).toBe(0);
    expect(computeNormalizedEditDistance(base, minorEdit)).toBeLessThanOrEqual(0.08);
    expect(computeNormalizedEditDistance(base, majorEdit)).toBeGreaterThan(0.08);
  });
});
