import { randomUUID } from "node:crypto";
import { type FastifyInstance } from "fastify";
import { z } from "zod";
import { JsonlEmailSourceAdapter } from "../adapters/emailSource.js";
import type { Task1Client } from "../clients/task1Client.js";
import type { AppConfig } from "../config.js";
import { LlmUpstreamError } from "../llm/claudeClient.js";
import { SpendLimitExceededError } from "../plumbing/spendGuard.js";
import { InboxProcessor } from "../pipeline/processor.js";
import {
  EmailSplitSchema,
  FollowupBucketSchema,
  HumanActionRequestSchema,
  InboundEmailRequestSchema,
} from "../schemas/inbox.js";
import { InboxStore } from "../storage/inboxStore.js";
import { renderThreePanePage } from "./ui.js";

const IngestCorpusRequestSchema = z.object({
  splits: z.array(EmailSplitSchema).min(1).default(["train", "dev"]),
  limit: z.number().int().min(1).max(100).optional(),
});

export interface ServerDeps {
  config: AppConfig;
  store: InboxStore;
  task1: Task1Client;
  getProcessor: () => InboxProcessor;
}

export function registerInboxRoutes(app: FastifyInstance, deps: ServerDeps): void {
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
    const messages = deps.store.listOutbox();
    return { outbox: messages, total: messages.length };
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

  async function renderUiPage(request: {
    query: { email_id?: string; filter?: string; msg?: string };
  }): Promise<string> {
    const activeFilter = request.query.filter ?? "all";
    const statusFilter =
      activeFilter === "pending_review" ? "pending_review" : undefined;
    const emails = deps.store.listEmails(
      statusFilter ? { status: statusFilter } : undefined
    );
    const followups = deps.store.listFollowups();
    const outbox = deps.store.listOutbox();
    const counts = deps.store.getSummaryCounts();

    const targetId = request.query.email_id ?? emails[0]?.email.email_id ?? "";
    const selected = targetId ? deps.store.getEmailDetail(targetId) : null;

    let task1Healthy = true;
    let task1StatusMessage = "OK";
    try {
      await deps.task1.getHealth("ui-health-check");
    } catch (err) {
      task1Healthy = false;
      task1StatusMessage = err instanceof Error ? err.message : "unreachable";
    }

    return renderThreePanePage({
      emails,
      selected,
      followups,
      outbox,
      counts,
      activeFilter,
      task1BaseUrl: deps.config.task1BaseUrl,
      task1Healthy,
      task1StatusMessage,
      isFixtureLlm: deps.config.useFixtureLlm || !deps.config.anthropicApiKey.trim(),
      flashMessage: request.query.msg ?? null,
    });
  }

  app.get("/", async (request, reply) => {
    const q = request.query as { email_id?: string; filter?: string; msg?: string };
    const html = await renderUiPage({ query: q });
    return reply.type("text/html; charset=utf-8").send(html);
  });

  app.get("/inbox", async (request, reply) => {
    const q = request.query as { email_id?: string; filter?: string; msg?: string };
    const html = await renderUiPage({ query: q });
    return reply.type("text/html; charset=utf-8").send(html);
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
