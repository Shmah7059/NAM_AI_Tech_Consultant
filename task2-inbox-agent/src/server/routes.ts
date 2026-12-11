import { randomUUID } from "node:crypto";
import { type FastifyInstance } from "fastify";
import { z } from "zod";
import { JsonlEmailSourceAdapter } from "../adapters/emailSource.js";
import { AutonomyEngine } from "../autonomy/ledger.js";
import type { Task1Client } from "../clients/task1Client.js";
import type { AppConfig } from "../config.js";
import {
  evaluateAndMaybePromote,
  rollbackPromotion,
  simulateTrainingEdits,
} from "../learning/promotion.js";
import { LlmUpstreamError, type LlmClient } from "../llm/claudeClient.js";
import { InboxProcessor } from "../pipeline/processor.js";
import { PromptRegistry } from "../plumbing/promptRegistry.js";
import { SpendLimitExceededError } from "../plumbing/spendGuard.js";
import {
  EmailSplitSchema,
  FollowupBucketSchema,
  HumanActionRequestSchema,
  InboundEmailRequestSchema,
} from "../schemas/inbox.js";
import { AutonomyStore } from "../storage/autonomyStore.js";
import { InboxStore } from "../storage/inboxStore.js";
import { LearningStore } from "../storage/learningStore.js";
import { renderAutonomyScreen, renderLearningScreen } from "./learningUi.js";
import { renderThreePanePage } from "./ui.js";

const IngestCorpusRequestSchema = z.object({
  splits: z.array(EmailSplitSchema).min(1).default(["train", "dev"]),
  limit: z.number().int().min(1).max(100).optional(),
});

const EvaluateCandidateRequestSchema = z.object({
  candidate_id: z.string().min(1).default("candidate-v2"),
  overrides: z.record(z.string(), z.string()).default({
    voice_guide: "v2",
    inbox_draft: "v2",
  }),
  use_learned_context: z.boolean().default(true),
  actor: z.string().min(1).default("support-lead"),
});

const KillSwitchRequestSchema = z.object({
  enabled: z.union([z.boolean(), z.enum(["true", "false"])]).transform((v) =>
    typeof v === "boolean" ? v : v === "true"
  ),
  actor: z.string().min(1).default("support-lead"),
  reason: z.string().optional(),
});

const DailyCapRequestSchema = z.object({
  daily_cap: z.coerce.number().int().min(1).max(500),
  actor: z.string().min(1).default("support-lead"),
});

const UndoRequestSchema = z.object({
  actor: z.string().min(1).default("support-lead"),
  reason: z.string().optional(),
  now_iso: z.string().optional(),
});

export interface ServerDeps {
  config: AppConfig;
  store: InboxStore;
  learningStore: LearningStore;
  autonomyStore: AutonomyStore;
  promptRegistry: PromptRegistry;
  task1: Task1Client;
  getLlm: () => LlmClient;
  getProcessor: () => InboxProcessor;
}

export function registerInboxRoutes(app: FastifyInstance, deps: ServerDeps): void {
  const autonomyEngine = new AutonomyEngine({
    inboxStore: deps.store,
    autonomyStore: deps.autonomyStore,
    task1: deps.task1,
  });

  // Parse HTML form submissions natively without external Fastify plugins.
  app.addContentTypeParser(
    "application/x-www-form-urlencoded",
    { parseAs: "string" },
    (_req, body, done) => {
      const params = new URLSearchParams(typeof body === "string" ? body : body.toString("utf-8"));
      const parsed: Record<string, string> = {};
      for (const [k, v] of params.entries()) {
        parsed[k] = v;
      }
      done(null, parsed);
    }
  );

  function getActivePromptVersions(): Record<string, string> {
    deps.promptRegistry.setActiveOverrides(deps.learningStore.getActivePromptOverrides());
    return {
      voice_guide: deps.promptRegistry.loadPrompt("voice_guide").version,
      inbox_classify: deps.promptRegistry.loadPrompt("inbox_classify").version,
      inbox_draft: deps.promptRegistry.loadPrompt("inbox_draft").version,
      inbox_guard: deps.promptRegistry.loadPrompt("inbox_guard").version,
      inbox_edit_analyze: deps.promptRegistry.loadPrompt("inbox_edit_analyze").version,
      inbox_judge: deps.promptRegistry.loadPrompt("inbox_judge").version,
    };
  }

  async function checkTask1Health(): Promise<{ healthy: boolean; message: string }> {
    try {
      await deps.task1.getHealth("ui-health-check");
      return { healthy: true, message: "OK" };
    } catch (err) {
      return { healthy: false, message: err instanceof Error ? err.message : "unreachable" };
    }
  }

  app.post("/api/inbound", async (request, reply) => {
    const reqId =
      typeof request.headers["x-request-id"] === "string"
        ? request.headers["x-request-id"]
        : randomUUID();
    const parsed = InboundEmailRequestSchema.safeParse(request.body);
    if (!parsed.success) {
      return reply.status(422).send({
        error: {
          code: "validation_error",
          message: parsed.error.issues.map((i) => i.message).join("; "),
          request_id: reqId,
        },
      });
    }

    try {
      const processor = deps.getProcessor();
      const result = await processor.processInbound(parsed.data, { runId: `webhook-${reqId}` });
      return await reply.status(result.deduplicated ? 200 : 201).send(result);
    } catch (err) {
      if (err instanceof LlmUpstreamError) {
        return await reply.status(503).send({
          error: { code: err.code, message: err.message, request_id: reqId },
        });
      }
      if (err instanceof SpendLimitExceededError) {
        return await reply.status(429).send({
          error: { code: "budget_exceeded", message: err.message, request_id: reqId },
        });
      }
      throw err;
    }
  });

  app.get("/api/emails", (request) => {
    const query = request.query as { status?: string; followup_bucket?: string };
    const items = deps.store.listEmails({
      ...(query.status ? { status: query.status } : {}),
      ...(query.followup_bucket ? { followupBucket: query.followup_bucket } : {}),
    });
    return {
      emails: items,
      total: items.length,
      counts: deps.store.getSummaryCounts(),
    };
  });

  app.get("/api/emails/:id", (request, reply) => {
    const { id } = request.params as { id: string };
    const detail = deps.store.getEmailDetail(id);
    if (!detail) {
      return reply.status(404).send({
        error: { code: "not_found", message: `Email '${id}' not found.` },
      });
    }
    return detail;
  });

  app.post("/api/emails/:id/actions", async (request, reply) => {
    const { id } = request.params as { id: string };
    const parsed = HumanActionRequestSchema.safeParse(request.body);
    if (!parsed.success) {
      return reply.status(422).send({
        error: {
          code: "validation_error",
          message: parsed.error.issues.map((i) => i.message).join("; "),
        },
      });
    }
    const existing = deps.store.getEmailDetail(id);
    if (!existing) {
      return reply.status(404).send({
        error: { code: "not_found", message: `Email '${id}' not found.` },
      });
    }
    const processor = deps.getProcessor();
    const updated = await processor.applyHumanAction(id, parsed.data);
    return reply.status(200).send(updated);
  });

  app.get("/api/followups", (request, reply) => {
    const { bucket } = request.query as { bucket?: string };
    if (bucket !== undefined) {
      const checked = FollowupBucketSchema.safeParse(bucket);
      if (!checked.success) {
        return reply.status(422).send({
          error: { code: "validation_error", message: `Invalid bucket '${bucket}'.` },
        });
      }
      const items = deps.store.listFollowups(checked.data);
      return { followups: items, total: items.length };
    }
    const items = deps.store.listFollowups();
    return { followups: items, total: items.length };
  });

  app.get("/api/outbox", () => {
    deps.store.finalizeMaturedAutoSends();
    const messages = deps.store.listOutbox();
    return { outbox: messages, total: messages.length };
  });

  app.post("/api/outbox/:outboxId/undo", (request, reply) => {
    const { outboxId } = request.params as { outboxId: string };
    const parsed = UndoRequestSchema.safeParse(request.body ?? {});
    if (!parsed.success) {
      return reply.status(422).send({ error: { code: "validation_error", message: "Invalid undo payload." } });
    }
    const res = deps.store.undoOutboxMessage({
      outboxId,
      actor: parsed.data.actor,
      ...(parsed.data.reason !== undefined ? { reason: parsed.data.reason } : {}),
      ...(parsed.data.now_iso !== undefined ? { nowIso: parsed.data.now_iso } : {}),
    });
    if (res.status === "not_found") {
      return reply.status(404).send({ error: { code: "not_found", message: `Outbox '${outboxId}' not found.` } });
    }
    if (res.status !== "undone") {
      return reply.status(409).send({
        error: {
          code: `undo_${res.status}`,
          message: `Cannot undo '${outboxId}': ${res.status} (5-minute window expired or ineligible).`,
        },
        outbox: res.outbox,
      });
    }
    deps.autonomyStore.recordAudit({
      kindKey: res.outbox?.kind_key ?? "*",
      eventType: "autosend_undone_within_window",
      prevStatus: "scheduled_undo_window",
      nextStatus: "undone",
      reason: parsed.data.reason ?? "Auto-send undone cleanly inside 5-minute window.",
      actor: parsed.data.actor,
      triggerRef: outboxId,
    });
    return reply.status(200).send({ status: "undone", outbox: res.outbox });
  });

  app.post("/api/ingest/corpus", async (request, reply) => {
    const parsed = IngestCorpusRequestSchema.safeParse(request.body ?? {});
    if (!parsed.success) {
      return reply.status(422).send({
        error: {
          code: "validation_error",
          message: parsed.error.issues.map((i) => i.message).join("; "),
        },
      });
    }
    try {
      const adapter = new JsonlEmailSourceAdapter(deps.config.emailsCorpusPath);
      const selected = adapter.loadMessages({ splits: parsed.data.splits });
      const capped =
        parsed.data.limit !== undefined ? selected.slice(0, parsed.data.limit) : selected;
      const processor = deps.getProcessor();
      let created = 0;
      let deduplicated = 0;
      for (const email of capped) {
        const res = await processor.processInbound(
          {
            source: "jsonl_corpus",
            message_id: email.message_id,
            thread_id: email.thread_id,
            in_reply_to: email.in_reply_to,
            from_email: email.from_email,
            from_name: email.from_name,
            to_email: email.to_email,
            subject: email.subject,
            body_text: email.body_text,
            received_at: email.received_at,
            attachments: email.attachments,
            split: email.split,
            scenario_type: email.scenario_type,
          },
          { emailId: email.email_id, runId: `corpus-${email.split}` }
        );
        if (res.deduplicated) deduplicated++;
        else created++;
      }
      return { loaded: capped.length, created, deduplicated };
    } catch (err) {
      if (err instanceof LlmUpstreamError) {
        return reply.status(503).send({
          error: { code: err.code, message: err.message },
        });
      }
      throw err;
    }
  });

  app.get("/api/learning", () => {
    deps.promptRegistry.setActiveOverrides(deps.learningStore.getActivePromptOverrides());
    return {
      active_prompt_versions: getActivePromptVersions(),
      prompts: deps.promptRegistry.listPromptMetadata(),
      lessons: deps.learningStore.listLessons(),
      edit_analyses: deps.learningStore.listEditAnalyses(100),
      few_shot_examples: deps.learningStore.listFewShotExamples(),
      promotions: deps.learningStore.listPromptPromotions(),
    };
  });

  app.post("/api/learning/simulate-15", async (request) => {
    const body = (request.body ?? {}) as { actor?: string; evaluate_rejected?: boolean };
    const actor = typeof body.actor === "string" && body.actor.trim() ? body.actor : "support-lead";
    const adapter = new JsonlEmailSourceAdapter(deps.config.emailsCorpusPath);
    const trainEmails = adapter.loadMessages({ splits: ["train"] });
    const devEmails = adapter.loadMessages({ splits: ["dev"] });
    const holdoutEmails = adapter.loadMessages({ splits: ["holdout"] });

    const llm = deps.getLlm();
    const sim = await simulateTrainingEdits({
      trainEmails,
      editCount: 15,
      inboxStore: deps.store,
      learningStore: deps.learningStore,
      autonomyStore: deps.autonomyStore,
      task1: deps.task1,
      llm,
      promptRegistry: deps.promptRegistry,
      modelFast: deps.config.modelFast,
      modelBalanced: deps.config.modelBalanced,
      confidenceThreshold: deps.config.draftConfidenceThreshold,
    });

    const promotion = await evaluateAndMaybePromote({
      candidateId: `v2-learned-${String(sim.active_lessons_count)}lessons`,
      candidateOverrides: { voice_guide: "v2", inbox_draft: "v2" },
      devEmails,
      holdoutEmails,
      promptsDir: deps.config.promptsDir,
      learningStore: deps.learningStore,
      autonomyStore: deps.autonomyStore,
      task1: deps.task1,
      llm,
      modelFast: deps.config.modelFast,
      modelBalanced: deps.config.modelBalanced,
      confidenceThreshold: deps.config.draftConfidenceThreshold,
      lessonTokenCap: deps.config.lessonTokenCap,
      fewShotTokenCap: deps.config.fewShotTokenCap,
      actor,
    });

    return { simulation: sim, promotion, active_prompt_versions: getActivePromptVersions() };
  });

  app.post("/api/learning/evaluate-candidate", async (request, reply) => {
    const parsed = EvaluateCandidateRequestSchema.safeParse(request.body ?? {});
    if (!parsed.success) {
      return reply.status(422).send({ error: { code: "validation_error", message: parsed.error.message } });
    }
    const adapter = new JsonlEmailSourceAdapter(deps.config.emailsCorpusPath);
    const devEmails = adapter.loadMessages({ splits: ["dev"] });
    const holdoutEmails = adapter.loadMessages({ splits: ["holdout"] });

    const promotion = await evaluateAndMaybePromote({
      candidateId: parsed.data.candidate_id,
      candidateOverrides: parsed.data.overrides,
      useLearnedContext: parsed.data.use_learned_context,
      devEmails,
      holdoutEmails,
      promptsDir: deps.config.promptsDir,
      learningStore: deps.learningStore,
      autonomyStore: deps.autonomyStore,
      task1: deps.task1,
      llm: deps.getLlm(),
      modelFast: deps.config.modelFast,
      modelBalanced: deps.config.modelBalanced,
      confidenceThreshold: deps.config.draftConfidenceThreshold,
      lessonTokenCap: deps.config.lessonTokenCap,
      fewShotTokenCap: deps.config.fewShotTokenCap,
      actor: parsed.data.actor,
    });
    return { promotion, active_prompt_versions: getActivePromptVersions() };
  });

  app.post("/api/learning/promotions/:promotionId/rollback", (request, reply) => {
    const { promotionId } = request.params as { promotionId: string };
    const body = (request.body ?? {}) as { actor?: string };
    const actor = typeof body.actor === "string" && body.actor.trim() ? body.actor : "support-lead";
    try {
      const rolledBack = rollbackPromotion({
        promotionId,
        learningStore: deps.learningStore,
        autonomyStore: deps.autonomyStore,
        promptRegistry: deps.promptRegistry,
        actor,
      });
      return { promotion: rolledBack, active_prompt_versions: getActivePromptVersions() };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      return reply.status(404).send({ error: { code: "not_found", message: msg } });
    }
  });

  app.get("/api/autonomy", () => {
    deps.store.finalizeMaturedAutoSends();
    return {
      controls: deps.autonomyStore.getControls(),
      kinds: deps.autonomyStore.listKinds(),
      audit: deps.autonomyStore.listAudit(100),
      outbox: deps.store.listOutbox(),
    };
  });

  app.post("/api/autonomy/:kindKey/activate", async (request, reply) => {
    const { kindKey } = request.params as { kindKey: string };
    const body = (request.body ?? {}) as { actor?: string; cited_article_ids?: string[] };
    const actor = typeof body.actor === "string" && body.actor.trim() ? body.actor : "support-lead";
    const vers = getActivePromptVersions();
    const promptVersion = `inbox_draft@${vers["inbox_draft"] ?? "v1"}+voice_guide@${vers["voice_guide"] ?? "v1"}`;
    const res = await autonomyEngine.activateKindWithFreshHashes({
      kindKey: decodeURIComponent(kindKey),
      actor,
      promptVersion,
      ...(Array.isArray(body.cited_article_ids) ? { evidenceArticleIds: body.cited_article_ids } : {}),
    });
    if (!res.ok) {
      return reply.status(409).send({ error: { code: "activation_rejected", message: res.error }, kind: res.kind });
    }
    return { status: "active", kind: res.kind };
  });

  app.post("/api/autonomy/:kindKey/demote", (request, reply) => {
    const { kindKey } = request.params as { kindKey: string };
    const body = (request.body ?? {}) as { actor?: string; reason?: string };
    const actor = typeof body.actor === "string" && body.actor.trim() ? body.actor : "support-lead";
    const reason = typeof body.reason === "string" && body.reason.trim() ? body.reason : "manual_demotion";
    const res = deps.autonomyStore.demoteKind({
      kindKey: decodeURIComponent(kindKey),
      reason,
      actor,
    });
    if (!res) {
      return reply.status(404).send({ error: { code: "not_found", message: `Unknown kind '${kindKey}'.` } });
    }
    return { kind: res };
  });

  app.post("/api/autonomy/kill-switch", (request, reply) => {
    const parsed = KillSwitchRequestSchema.safeParse(request.body ?? {});
    if (!parsed.success) {
      return reply.status(422).send({ error: { code: "validation_error", message: parsed.error.message } });
    }
    const controls = deps.autonomyStore.setKillSwitch(
      parsed.data.enabled,
      parsed.data.actor,
      parsed.data.reason
    );
    return { controls };
  });

  app.post("/api/autonomy/daily-cap", (request, reply) => {
    const parsed = DailyCapRequestSchema.safeParse(request.body ?? {});
    if (!parsed.success) {
      return reply.status(422).send({ error: { code: "validation_error", message: parsed.error.message } });
    }
    const controls = deps.autonomyStore.updateDailyCap(parsed.data.daily_cap, parsed.data.actor);
    return { controls };
  });

  app.post("/api/autonomy/check-kb-drift", async () => {
    const kinds = deps.autonomyStore.listKinds().filter((k) => k.status === "active" || k.status === "eligible");
    const demoted: Array<{ kind_key: string; reason: string }> = [];
    for (const k of kinds) {
      const reason = await autonomyEngine.checkKbDriftForKind(k);
      if (reason) demoted.push({ kind_key: k.kind_key, reason });
    }
    return { checked: kinds.length, demoted };
  });

  async function renderUiPage(request: {
    query: { email_id?: string; filter?: string; msg?: string };
  }): Promise<string> {
    deps.store.finalizeMaturedAutoSends();
    const activeFilter = request.query.filter ?? "all";
    const statusFilter =
      activeFilter === "pending_review" ? "pending_review" : undefined;
    const emails = deps.store.listEmails(
      statusFilter ? { status: statusFilter } : undefined
    );
    const followups = deps.store.listFollowups();
    const outbox = deps.store.listOutbox();
    const counts = deps.store.getSummaryCounts();
    const controls = deps.autonomyStore.getControls();

    const targetId = request.query.email_id ?? emails[0]?.email.email_id ?? "";
    const selected = targetId ? deps.store.getEmailDetail(targetId) : null;
    const t1Health = await checkTask1Health();

    return renderThreePanePage({
      emails,
      selected,
      followups,
      outbox,
      counts,
      activeFilter,
      task1BaseUrl: deps.config.task1BaseUrl,
      task1Healthy: t1Health.healthy,
      task1StatusMessage: t1Health.message,
      isFixtureLlm: deps.config.useFixtureLlm || !deps.config.anthropicApiKey.trim(),
      killSwitchEnabled: controls.kill_switch_enabled,
      dailyCap: controls.daily_cap,
      autoSentToday: controls.auto_sent_today,
      flashMessage: request.query.msg ?? null,
    });
  }

  app.get("/", async (request, reply) => {
    const q = request.query as { email_id?: string; filter?: string; msg?: string };
    return reply.type("text/html; charset=utf-8").send(await renderUiPage({ query: q }));
  });

  app.get("/inbox", async (request, reply) => {
    const q = request.query as { email_id?: string; filter?: string; msg?: string };
    return reply.type("text/html; charset=utf-8").send(await renderUiPage({ query: q }));
  });

  app.get("/learning", async (request, reply) => {
    const q = request.query as { msg?: string };
    const t1Health = await checkTask1Health();
    const html = renderLearningScreen({
      controls: deps.autonomyStore.getControls(),
      activePromptVersions: getActivePromptVersions(),
      promotions: deps.learningStore.listPromptPromotions(),
      lessons: deps.learningStore.listLessons(),
      analyses: deps.learningStore.listEditAnalyses(50),
      fewShots: deps.learningStore.listFewShotExamples(),
      task1Healthy: t1Health.healthy,
      isFixtureLlm: deps.config.useFixtureLlm || !deps.config.anthropicApiKey.trim(),
      flashMessage: q.msg ?? null,
    });
    return reply.type("text/html; charset=utf-8").send(html);
  });

  app.get("/autonomy", async (request, reply) => {
    const q = request.query as { msg?: string };
    deps.store.finalizeMaturedAutoSends();
    const t1Health = await checkTask1Health();
    const html = renderAutonomyScreen({
      controls: deps.autonomyStore.getControls(),
      activePromptVersions: getActivePromptVersions(),
      kinds: deps.autonomyStore.listKinds(),
      outbox: deps.store.listOutbox(),
      audit: deps.autonomyStore.listAudit(60),
      task1Healthy: t1Health.healthy,
      isFixtureLlm: deps.config.useFixtureLlm || !deps.config.anthropicApiKey.trim(),
      flashMessage: q.msg ?? null,
    });
    return reply.type("text/html; charset=utf-8").send(html);
  });

  app.post("/ui/learning/simulate-15", async (_request, reply) => {
    try {
      const adapter = new JsonlEmailSourceAdapter(deps.config.emailsCorpusPath);
      const llm = deps.getLlm();
      const sim = await simulateTrainingEdits({
        trainEmails: adapter.loadMessages({ splits: ["train"] }),
        editCount: 15,
        inboxStore: deps.store,
        learningStore: deps.learningStore,
        autonomyStore: deps.autonomyStore,
        task1: deps.task1,
        llm,
        promptRegistry: deps.promptRegistry,
        modelFast: deps.config.modelFast,
        modelBalanced: deps.config.modelBalanced,
        confidenceThreshold: deps.config.draftConfidenceThreshold,
      });
      const promo = await evaluateAndMaybePromote({
        candidateId: `v2-learned-${String(sim.active_lessons_count)}lessons`,
        candidateOverrides: { voice_guide: "v2", inbox_draft: "v2" },
        devEmails: adapter.loadMessages({ splits: ["dev"] }),
        holdoutEmails: adapter.loadMessages({ splits: ["holdout"] }),
        promptsDir: deps.config.promptsDir,
        learningStore: deps.learningStore,
        autonomyStore: deps.autonomyStore,
        task1: deps.task1,
        llm,
        modelFast: deps.config.modelFast,
        modelBalanced: deps.config.modelBalanced,
        confidenceThreshold: deps.config.draftConfidenceThreshold,
        lessonTokenCap: deps.config.lessonTokenCap,
        fewShotTokenCap: deps.config.fewShotTokenCap,
        actor: "ui-consultant",
      });
      return await reply.redirect(
        `/learning?msg=${encodeURIComponent(`Simulated ${String(sim.edits_applied)} train edits (${String(sim.active_lessons_count)} active lessons). Gate: ${promo.status.toUpperCase()} — ${promo.decision_reason}`)}`
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      return await reply.redirect(`/learning?msg=${encodeURIComponent(`Simulation failed: ${msg}`)}`);
    }
  });

  app.post("/ui/learning/test-rejected-candidate", async (_request, reply) => {
    try {
      const adapter = new JsonlEmailSourceAdapter(deps.config.emailsCorpusPath);
      const promo = await evaluateAndMaybePromote({
        candidateId: "v2-bloated-regression-test",
        candidateOverrides: { voice_guide: "v2_bloated", inbox_draft: "v2" },
        devEmails: adapter.loadMessages({ splits: ["dev"] }),
        holdoutEmails: adapter.loadMessages({ splits: ["holdout"] }),
        promptsDir: deps.config.promptsDir,
        learningStore: deps.learningStore,
        autonomyStore: deps.autonomyStore,
        task1: deps.task1,
        llm: deps.getLlm(),
        modelFast: deps.config.modelFast,
        modelBalanced: deps.config.modelBalanced,
        confidenceThreshold: deps.config.draftConfidenceThreshold,
        lessonTokenCap: deps.config.lessonTokenCap,
        fewShotTokenCap: deps.config.fewShotTokenCap,
        actor: "ui-consultant",
      });
      return await reply.redirect(
        `/learning?msg=${encodeURIComponent(`Candidate '${promo.candidate_id}' status=${promo.status}: ${promo.decision_reason}`)}`
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      return await reply.redirect(`/learning?msg=${encodeURIComponent(`Evaluation failed: ${msg}`)}`);
    }
  });

  app.post("/ui/learning/promotions/:promotionId/rollback", async (request, reply) => {
    const { promotionId } = request.params as { promotionId: string };
    try {
      const rolled = rollbackPromotion({
        promotionId,
        learningStore: deps.learningStore,
        autonomyStore: deps.autonomyStore,
        promptRegistry: deps.promptRegistry,
        actor: "ui-consultant",
      });
      return await reply.redirect(
        `/learning?msg=${encodeURIComponent(`Rolled back ${rolled.candidate_id}; restored baseline prompts & demoted active auto-send kinds.`)}`
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      return await reply.redirect(`/learning?msg=${encodeURIComponent(`Rollback failed: ${msg}`)}`);
    }
  });

  app.post("/ui/autonomy/kill-switch", async (request, reply) => {
    const parsed = KillSwitchRequestSchema.safeParse(request.body ?? {});
    if (parsed.success) {
      deps.autonomyStore.setKillSwitch(parsed.data.enabled, "ui-consultant");
      return reply.redirect(
        `/autonomy?msg=${encodeURIComponent(`Global kill switch ${parsed.data.enabled ? "ACTIVATED (auto-send halted)" : "CLEARED (armed)"}.`)}`
      );
    }
    return reply.redirect("/autonomy?msg=Invalid+kill+switch+request.");
  });

  app.post("/ui/autonomy/daily-cap", async (request, reply) => {
    const parsed = DailyCapRequestSchema.safeParse(request.body ?? {});
    if (parsed.success) {
      deps.autonomyStore.updateDailyCap(parsed.data.daily_cap, "ui-consultant");
      return reply.redirect(`/autonomy?msg=${encodeURIComponent(`Daily auto-send cap set to ${String(parsed.data.daily_cap)}.`)}`);
    }
    return reply.redirect("/autonomy?msg=Invalid+daily+cap+value.");
  });

  app.post("/ui/autonomy/check-kb-drift", async (_request, reply) => {
    const kinds = deps.autonomyStore.listKinds().filter((k) => k.status === "active" || k.status === "eligible");
    let count = 0;
    for (const k of kinds) {
      const r = await autonomyEngine.checkKbDriftForKind(k);
      if (r) count++;
    }
    return reply.redirect(
      `/autonomy?msg=${encodeURIComponent(`Checked ${String(kinds.length)} elevated kinds against Task 1 KB; demoted ${String(count)}.`)}`
    );
  });

  app.post("/ui/autonomy/:kindKey/activate", async (request, reply) => {
    const { kindKey } = request.params as { kindKey: string };
    const vers = getActivePromptVersions();
    const res = await autonomyEngine.activateKindWithFreshHashes({
      kindKey: decodeURIComponent(kindKey),
      actor: "ui-consultant",
      promptVersion: `inbox_draft@${vers["inbox_draft"] ?? "v1"}+voice_guide@${vers["voice_guide"] ?? "v1"}`,
    });
    return reply.redirect(
      `/autonomy?msg=${encodeURIComponent(res.ok ? `Activated auto-send for ${decodeURIComponent(kindKey)}.` : res.error ?? "Activation rejected.")}`
    );
  });

  app.post("/ui/autonomy/:kindKey/demote", async (request, reply) => {
    const { kindKey } = request.params as { kindKey: string };
    deps.autonomyStore.demoteKind({
      kindKey: decodeURIComponent(kindKey),
      reason: "manual_demotion",
      actor: "ui-consultant",
    });
    return reply.redirect(`/autonomy?msg=${encodeURIComponent(`Demoted ${decodeURIComponent(kindKey)} back to draft-only.`)}`);
  });

  app.post("/ui/outbox/:outboxId/undo", async (request, reply) => {
    const { outboxId } = request.params as { outboxId: string };
    const res = deps.store.undoOutboxMessage({ outboxId, actor: "ui-consultant" });
    if (res.status === "undone") {
      deps.autonomyStore.recordAudit({
        kindKey: res.outbox?.kind_key ?? "*",
        eventType: "autosend_undone_within_window",
        prevStatus: "scheduled_undo_window",
        nextStatus: "undone",
        reason: "Operator clicked Undo Auto-Send within 5-minute window.",
        actor: "ui-consultant",
        triggerRef: outboxId,
      });
    }
    const q = new URLSearchParams({
      msg:
        res.status === "undone"
          ? `Undid auto-send ${outboxId} and returned email to review queue.`
          : `Could not undo ${outboxId}: ${res.status}.`,
    });
    return reply.redirect(`/autonomy?${q.toString()}`);
  });

  app.post("/ui/emails/:id/action", async (request, reply) => {
    const { id } = request.params as { id: string };
    const parsed = HumanActionRequestSchema.safeParse(request.body);
    if (!parsed.success) {
      return reply.redirect(`/?email_id=${encodeURIComponent(id)}&msg=${encodeURIComponent("Invalid form action.")}`);
    }
    const processor = deps.getProcessor();
    const updated = await processor.applyHumanAction(id, parsed.data);
    const msg = `Recorded '${parsed.data.action}' for ${updated.email.email_id} (status=${updated.status}).`;
    return reply.redirect(`/?email_id=${encodeURIComponent(id)}&msg=${encodeURIComponent(msg)}`);
  });

  app.post("/ui/ingest-corpus", async (_request, reply) => {
    try {
      const adapter = new JsonlEmailSourceAdapter(deps.config.emailsCorpusPath);
      const selected = adapter.loadMessages({ splits: ["train", "dev"] });
      const processor = deps.getProcessor();
      let created = 0;
      for (const email of selected) {
        const res = await processor.processInbound(
          {
            source: "jsonl_corpus",
            message_id: email.message_id,
            thread_id: email.thread_id,
            in_reply_to: email.in_reply_to,
            from_email: email.from_email,
            from_name: email.from_name,
            to_email: email.to_email,
            subject: email.subject,
            body_text: email.body_text,
            received_at: email.received_at,
            attachments: email.attachments,
            split: email.split,
            scenario_type: email.scenario_type,
          },
          { emailId: email.email_id, runId: `ui-corpus-${email.split}` }
        );
        if (!res.deduplicated) created++;
      }
      return await reply.redirect(
        `/?msg=${encodeURIComponent(`Loaded ${String(selected.length)} train/dev emails (${String(created)} new).`)}`
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      return await reply.redirect(`/?msg=${encodeURIComponent(`Corpus load failed: ${msg}`)}`);
    }
  });
}
