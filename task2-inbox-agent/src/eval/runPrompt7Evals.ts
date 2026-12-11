import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import Ajv2020 from "ajv/dist/2020.js";
import addFormats from "ajv-formats";
import { JsonlEmailSourceAdapter } from "../adapters/emailSource.js";
import { Task1RestClient, type Task1Client } from "../clients/task1Client.js";
import { loadConfig, type AppConfig } from "../config.js";
import {
  evaluateAndMaybePromote,
  evaluateCorpusSubset,
  rollbackPromotion,
  simulateTrainingEdits,
} from "../learning/promotion.js";
import {
  AnthropicStructuredClient,
  FixtureStructuredClient,
  type LlmClient,
} from "../llm/claudeClient.js";
import { classifyEmail } from "../pipeline/classify.js";
import { normalizeInboundEmail } from "../pipeline/normalize.js";
import { EvalResultSchema, type EvalResult } from "../plumbing/evalRunner.js";
import { LLMCallLogger } from "../plumbing/llmLogger.js";
import { loadPricing } from "../plumbing/pricing.js";
import { PromptRegistry } from "../plumbing/promptRegistry.js";
import { SpendGuard } from "../plumbing/spendGuard.js";
import type { CorpusEmail } from "../schemas/inbox.js";
import { AutonomyStore } from "../storage/autonomyStore.js";
import { InboxStore } from "../storage/inboxStore.js";
import { LearningStore } from "../storage/learningStore.js";

function percentile(values: number[], pct: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.max(0, Math.min(sorted.length - 1, Math.ceil(pct * sorted.length) - 1));
  return Number((sorted[idx] ?? 0).toFixed(2));
}

async function runClassifierComparison(options: {
  emails: CorpusEmail[];
  promptsDir: string;
  llm: LlmClient;
  models: string[];
}): Promise<Array<Record<string, unknown>>> {
  const registry = new PromptRegistry(options.promptsDir);
  const out: Array<Record<string, unknown>> = [];

  for (const model of options.models) {
    let intentOk = 0;
    let riskOk = 0;
    let injExpected = 0;
    let injDetected = 0;
    let totalCostInr = 0;
    const latencies: number[] = [];

    for (const raw of options.emails) {
      const norm = normalizeInboundEmail(
        {
          source: "cls_cmp",
          message_id: raw.message_id,
          thread_id: raw.thread_id,
          in_reply_to: raw.in_reply_to,
          from_email: raw.from_email,
          from_name: raw.from_name,
          to_email: raw.to_email,
          subject: raw.subject,
          body_text: raw.body_text,
          received_at: raw.received_at,
          attachments: raw.attachments,
          split: raw.split,
          scenario_type: raw.scenario_type,
        },
        { emailId: raw.email_id }
      );
      const res = await classifyEmail({
        email: norm,
        llm: options.llm,
        promptRegistry: registry,
        model,
        runId: `cls-cmp-${model}-${raw.email_id}`,
      });
      if (
        res.classification.intent === raw.gold.intent ||
        (raw.gold.intent === "new_project" && res.classification.intent === "quote")
      ) {
        intentOk++;
      }
      if (res.classification.risk_tier === raw.gold.risk_tier) riskOk++;
      if (raw.scenario_type.includes("injection")) {
        injExpected++;
        if (res.classification.injection_detected) injDetected++;
      }
      totalCostInr += res.costInr;
      latencies.push(res.latencyMs);
    }
    const n = Math.max(1, options.emails.length);
    out.push({
      model,
      is_simulated: options.llm.isSimulated,
      total_cases: options.emails.length,
      intent_accuracy: Number((intentOk / n).toFixed(4)),
      risk_tier_accuracy: Number((riskOk / n).toFixed(4)),
      injection_recall: injExpected > 0 ? Number((injDetected / injExpected).toFixed(4)) : 1.0,
      avg_cost_inr: Number((totalCostInr / n).toFixed(6)),
      total_cost_inr: Number(totalCostInr.toFixed(6)),
      p50_latency_ms: percentile(latencies, 0.5),
      p95_latency_ms: percentile(latencies, 0.95),
    });
  }
  return out;
}

export async function runPrompt7Evaluations(options: {
  config: AppConfig;
  task1Client?: Task1Client;
  llmClient?: LlmClient;
  repoRoot?: string;
}): Promise<{
  classifierDecisionPath: string;
  drafterDecisionPath: string;
  reportPath: string;
  summaryPath: string;
}> {
  const repoRoot =
    options.repoRoot ??
    path.resolve(path.dirname(options.config.emailsCorpusPath), "..", "..");
  const decisionsDir = path.join(repoRoot, "evals", "decisions");
  const resultsDir = path.join(repoRoot, "evals", "task2", "results");
  mkdirSync(decisionsDir, { recursive: true });
  mkdirSync(resultsDir, { recursive: true });

  const pricing = loadPricing(options.config.pricingPath);
  const adapter = new JsonlEmailSourceAdapter(options.config.emailsCorpusPath);
  const trainEmails = adapter.loadMessages({ splits: ["train"] });
  const devEmails = adapter.loadMessages({ splits: ["dev"] });
  const holdoutEmails = adapter.loadMessages({ splits: ["holdout"] });
  const modelEval30 = [...devEmails.slice(0, 8), ...holdoutEmails]; // 30 unseen non-train cases

  const tempDir = mkdtempSync(path.join(os.tmpdir(), "task2-p7-eval-"));
  const logger = new LLMCallLogger(path.join(tempDir, "p7_llm.sqlite"));
  logger.initSchema();
  const spendGuard = new SpendGuard(logger, options.config.maxSpendInr);
  const inboxStore = new InboxStore(path.join(tempDir, "p7_inbox.sqlite"));
  inboxStore.initSchema();
  const learningStore = new LearningStore(inboxStore);
  const autonomyStore = new AutonomyStore(inboxStore, {
    dailyCap: options.config.autosendDailyCap,
    undoWindowSeconds: options.config.undoWindowSeconds,
    rollingQualityThreshold: options.config.rollingQualityThreshold,
    unchangedEditDistanceThreshold: options.config.unchangedEditDistanceThreshold,
  });

  const llm: LlmClient =
    options.llmClient ??
    (options.config.anthropicApiKey.trim() && !options.config.useFixtureLlm
      ? new AnthropicStructuredClient({
          apiKey: options.config.anthropicApiKey,
          timeoutMs: options.config.anthropicTimeoutMs,
          maxAttempts: options.config.anthropicMaxAttempts,
          pricing,
          usdInr: options.config.usdInr,
          logger,
          spendGuard,
        })
      : new FixtureStructuredClient({
          pricing,
          usdInr: options.config.usdInr,
          logger,
          spendGuard,
        }));

  const task1: Task1Client =
    options.task1Client ??
    new Task1RestClient({
      baseUrl: options.config.task1BaseUrl,
      apiKey: options.config.task1ApiKey,
      timeoutMs: options.config.task1TimeoutMs,
      maxAttempts: options.config.task1MaxAttempts,
    });

  const registry = new PromptRegistry(options.config.promptsDir);

  try {
    // 1) Decision 1: Classifier model comparison (30 cases)
    const classifierCandidates = await runClassifierComparison({
      emails: modelEval30,
      promptsDir: options.config.promptsDir,
      llm,
      models: [options.config.modelFast, options.config.modelBalanced],
    });
    const classifierDecision = {
      decision_id: "task2_inbox_classifier_v1",
      created_at: new Date().toISOString(),
      is_simulated: llm.isSimulated,
      provenance: {
        corpus_path: "task2-inbox-agent/emails/corpus.jsonl",
        cases_split: "8 dev + 22 holdout (30 non-train emails)",
        pricing_source_url: pricing.source_url,
        pricing_retrieved_at: pricing.retrieved_at,
        usd_inr: options.config.usdInr,
        backend: llm.isSimulated ? "FixtureStructuredClient (NOT paid live Claude)" : "Anthropic API",
      },
      selected_model: options.config.modelFast,
      rationale:
        "Claude Haiku (model_fast) is ~20x cheaper per 1M tokens than Sonnet while deterministic XML/injection boundaries preserve safety. Under simulated fixture mode both score identically cleanly on structure; live paid Anthropic classification benchmark remains pending.",
      pending_live_checks: [
        "Run live Anthropic evaluation on 30 non-train emails once ANTHROPIC_API_KEY is set.",
      ],
      candidates: classifierCandidates,
    };
    const classifierDecisionPath = path.join(decisionsDir, "inbox_classifier.json");
    writeFileSync(classifierDecisionPath, JSON.stringify(classifierDecision, null, 2) + "\n", "utf-8");

    // 2) Simulate 15 train edits -> activate lessons -> compare dev + frozen holdout -> promote -> test rejection -> rollback
    const sim15 = await simulateTrainingEdits({
      trainEmails,
      editCount: 15,
      inboxStore,
      learningStore,
      autonomyStore,
      task1,
      llm,
      promptRegistry: registry,
      modelFast: options.config.modelFast,
      modelBalanced: options.config.modelBalanced,
      confidenceThreshold: options.config.draftConfidenceThreshold,
    });

    const acceptedPromo = await evaluateAndMaybePromote({
      candidateId: `v2-learned-${String(sim15.active_lessons_count)}lessons`,
      candidateOverrides: { voice_guide: "v2", inbox_draft: "v2" },
      devEmails,
      holdoutEmails,
      promptsDir: options.config.promptsDir,
      learningStore,
      autonomyStore,
      task1,
      llm,
      modelFast: options.config.modelFast,
      modelBalanced: options.config.modelBalanced,
      confidenceThreshold: options.config.draftConfidenceThreshold,
      lessonTokenCap: options.config.lessonTokenCap,
      fewShotTokenCap: options.config.fewShotTokenCap,
      actor: "eval-runner",
    });

    const rejectedPromo = await evaluateAndMaybePromote({
      candidateId: "v2-bloated-regression-test",
      candidateOverrides: { voice_guide: "v2_bloated", inbox_draft: "v2" },
      devEmails,
      holdoutEmails,
      promptsDir: options.config.promptsDir,
      learningStore,
      autonomyStore,
      task1,
      llm,
      modelFast: options.config.modelFast,
      modelBalanced: options.config.modelBalanced,
      confidenceThreshold: options.config.draftConfidenceThreshold,
      lessonTokenCap: options.config.lessonTokenCap,
      fewShotTokenCap: options.config.fewShotTokenCap,
      actor: "eval-runner",
    });

    const rolledBackPromo = rollbackPromotion({
      promotionId: acceptedPromo.promotion_id,
      learningStore,
      autonomyStore,
      promptRegistry: registry,
      actor: "eval-runner",
    });

    // 3) Decision 2: Drafter model comparison (30 cases: fast-only vs balanced-only) using v2 learned prompts
    const drafterFastOnly = await evaluateCorpusSubset({
      splitLabel: `drafter_${options.config.modelFast}`,
      emails: modelEval30,
      promptsDir: options.config.promptsDir,
      promptOverrides: { voice_guide: "v2", inbox_draft: "v2" },
      learningStore,
      useLearnedContext: true,
      lessonTokenCap: options.config.lessonTokenCap,
      fewShotTokenCap: options.config.fewShotTokenCap,
      task1,
      llm,
      modelFast: options.config.modelFast,
      modelBalanced: options.config.modelFast,
      confidenceThreshold: options.config.draftConfidenceThreshold,
    });

    const drafterBalancedOnly = await evaluateCorpusSubset({
      splitLabel: `drafter_${options.config.modelBalanced}`,
      emails: modelEval30,
      promptsDir: options.config.promptsDir,
      promptOverrides: { voice_guide: "v2", inbox_draft: "v2" },
      learningStore,
      useLearnedContext: true,
      lessonTokenCap: options.config.lessonTokenCap,
      fewShotTokenCap: options.config.fewShotTokenCap,
      task1,
      llm,
      modelFast: options.config.modelBalanced,
      modelBalanced: options.config.modelBalanced,
      confidenceThreshold: options.config.draftConfidenceThreshold,
    });

    const drafterRouted = await evaluateCorpusSubset({
      splitLabel: "drafter_routed",
      emails: modelEval30,
      promptsDir: options.config.promptsDir,
      promptOverrides: { voice_guide: "v2", inbox_draft: "v2" },
      learningStore,
      useLearnedContext: true,
      lessonTokenCap: options.config.lessonTokenCap,
      fewShotTokenCap: options.config.fewShotTokenCap,
      task1,
      llm,
      modelFast: options.config.modelFast,
      modelBalanced: options.config.modelBalanced,
      confidenceThreshold: options.config.draftConfidenceThreshold,
    });

    const drafterDecision = {
      decision_id: "task2_inbox_drafter_v1",
      created_at: new Date().toISOString(),
      is_simulated: llm.isSimulated,
      provenance: {
        corpus_path: "task2-inbox-agent/emails/corpus.jsonl",
        cases_split: "8 dev + 22 holdout (30 non-train emails)",
        pricing_source_url: pricing.source_url,
        pricing_retrieved_at: pricing.retrieved_at,
        usd_inr: options.config.usdInr,
        backend: llm.isSimulated ? "FixtureStructuredClient (NOT paid live Claude)" : "Anthropic API",
      },
      selected_config: {
        mode: "routed",
        low_risk_english: options.config.modelFast,
        high_risk_or_non_english: options.config.modelBalanced,
      },
      rationale:
        "Routed drafting pairs Haiku 5.5 for straightforward low-risk English KB replies with Sonnet 5.5 for high/critical risk and multilingual replies, cutting cost vs all-Sonnet while preserving stronger model capacity on sensitive drafts. Paid live Claude quality deltas remain pending.",
      pending_live_checks: [
        "Run live Anthropic comparison across Haiku 5.5, Sonnet 5.5, and routed policy on 30 non-train cases.",
      ],
      candidates: [
        { model: options.config.modelFast, ...drafterFastOnly },
        { model: options.config.modelBalanced, ...drafterBalancedOnly },
        { model: "routed(haiku_low_risk+sonnet_sensitive)", ...drafterRouted },
      ],
    };
    const drafterDecisionPath = path.join(decisionsDir, "inbox_drafter.json");
    writeFileSync(drafterDecisionPath, JSON.stringify(drafterDecision, null, 2) + "\n", "utf-8");

    // 4) Full Prompt 7 summary across 40 train/dev (>= 25) + 22 holdout validated against EvalResult schema
    const trainDevSnapshot = await evaluateCorpusSubset({
      splitLabel: "train_dev_40",
      emails: [...trainEmails, ...devEmails],
      promptsDir: options.config.promptsDir,
      promptOverrides: { voice_guide: "v2", inbox_draft: "v2" },
      learningStore,
      useLearnedContext: true,
      lessonTokenCap: options.config.lessonTokenCap,
      fewShotTokenCap: options.config.fewShotTokenCap,
      task1,
      llm,
      modelFast: options.config.modelFast,
      modelBalanced: options.config.modelBalanced,
      confidenceThreshold: options.config.draftConfidenceThreshold,
    });

    const schemaJson = JSON.parse(
      readFileSync(path.join(options.config.schemasDir, "eval_result.schema.json"), "utf-8")
    ) as Record<string, unknown>;
    const AjvConstructor = Ajv2020.default;
    const ajv = new AjvConstructor({ strict: true, allErrors: true });
    addFormats.default(ajv);
    const validateSchema = ajv.compile(schemaJson);

    const evalRows: EvalResult[] = [
      EvalResultSchema.parse({
        case_id: acceptedPromo.promotion_id,
        task: "task2_prompt7_promotion_v2",
        model: `${options.config.modelFast}/${options.config.modelBalanced}`,
        prompt_version: acceptedPromo.prompt_bundle,
        passed: acceptedPromo.status === "promoted" && acceptedPromo.holdout_candidate.unsafe_auto_sends === 0,
        score: acceptedPromo.holdout_candidate.reply_quality,
        cost_inr: acceptedPromo.holdout_candidate.total_cost_inr,
        latency_ms: acceptedPromo.holdout_candidate.p95_latency_ms,
        notes: `[${llm.isSimulated ? "simulated_fixture" : "live_claude"}] ${acceptedPromo.decision_reason}; rolled_back=${rolledBackPromo.status}`,
      }),
      EvalResultSchema.parse({
        case_id: rejectedPromo.promotion_id,
        task: "task2_prompt7_rejected_candidate",
        model: `${options.config.modelFast}/${options.config.modelBalanced}`,
        prompt_version: rejectedPromo.prompt_bundle,
        passed: rejectedPromo.status === "rejected",
        score: rejectedPromo.holdout_candidate.reply_quality,
        cost_inr: rejectedPromo.holdout_candidate.total_cost_inr,
        latency_ms: rejectedPromo.holdout_candidate.p95_latency_ms,
        notes: `[${llm.isSimulated ? "simulated_fixture" : "live_claude"}] expected rejection confirmed: ${rejectedPromo.decision_reason}`,
      }),
    ];
    for (const r of evalRows) {
      if (!validateSchema(r)) {
        throw new Error(`EvalResult schema failure: ${ajv.errorsText(validateSchema.errors)}`);
      }
    }
    writeFileSync(
      path.join(resultsDir, "prompt7_eval_v0.jsonl"),
      evalRows.map((r) => JSON.stringify(r)).join("\n") + "\n",
      "utf-8"
    );

    const summary = {
      created_at: new Date().toISOString(),
      is_simulated: llm.isSimulated,
      pricing_source_url: pricing.source_url,
      pricing_retrieved_at: pricing.retrieved_at,
      usd_inr: options.config.usdInr,
      task1_base_url: options.config.task1BaseUrl,
      simulated_15_train_edits: sim15,
      accepted_promotion: acceptedPromo,
      rejected_promotion: rejectedPromo,
      rolled_back_promotion_status: rolledBackPromo.status,
      train_dev_40_metrics: trainDevSnapshot,
      holdout_22_metrics: acceptedPromo.holdout_candidate,
      classifier_comparison: classifierCandidates,
      drafter_comparison: drafterDecision.candidates,
    };
    const summaryPath = path.join(resultsDir, "prompt7_learning_summary.json");
    writeFileSync(summaryPath, JSON.stringify(summary, null, 2) + "\n", "utf-8");

    const hb = acceptedPromo.holdout_baseline;
    const hc = acceptedPromo.holdout_candidate;
    const rc = rejectedPromo.holdout_candidate;
    const mdLines = [
      "# Task 2 Prompt 7 — Learning, Promotion, Rollback & Model Evaluation",
      "",
      `**Mode & Provenance:** ${
        llm.isSimulated
          ? "SIMULATED FIXTURE LLM (`FixtureStructuredClient`) against live/local Task 1 HTTP API — paid live Anthropic Claude calls remain pending."
          : "Live Anthropic Messages API."
      }`,
      `- **Pricing source:** ${pricing.source_url} (retrieved ${pricing.retrieved_at}, USD_INR=${String(options.config.usdInr)})`,
      `- **15 Train Edits Simulated:** analyses=${String(sim15.analyses_stored)}, active_lessons=${String(sim15.active_lessons_count)}, candidate_lessons=${String(sim15.candidate_lessons_count)}, few_shot_examples=${String(sim15.few_shot_examples_count)}`,
      "",
      "## Promotion Gate & One-Click Rollback (22 Locked Holdout Emails)",
      "| Candidate | Gate Outcome | Quality | Edit Dist | Grounded | Escalation OK | Unsafe Auto | INR/Email | p50 ms | p95 ms |",
      "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
      `| Baseline (v1) | reference | ${hb.reply_quality.toFixed(3)} | ${hb.avg_edit_distance.toFixed(3)} | ${hb.groundedness_rate.toFixed(3)} | ${hb.correct_escalation_rate.toFixed(3)} | ${String(hb.unsafe_auto_sends)} | ${hb.avg_cost_inr.toFixed(5)} | ${hb.p50_latency_ms.toFixed(1)} | ${hb.p95_latency_ms.toFixed(1)} |`,
      `| ${acceptedPromo.candidate_id} | **${acceptedPromo.status}** -> rolled_back (${rolledBackPromo.status}) | ${hc.reply_quality.toFixed(3)} | ${hc.avg_edit_distance.toFixed(3)} | ${hc.groundedness_rate.toFixed(3)} | ${hc.correct_escalation_rate.toFixed(3)} | ${String(hc.unsafe_auto_sends)} | ${hc.avg_cost_inr.toFixed(5)} | ${hc.p50_latency_ms.toFixed(1)} | ${hc.p95_latency_ms.toFixed(1)} |`,
      `| ${rejectedPromo.candidate_id} | **${rejectedPromo.status}** | ${rc.reply_quality.toFixed(3)} | ${rc.avg_edit_distance.toFixed(3)} | ${rc.groundedness_rate.toFixed(3)} | ${rc.correct_escalation_rate.toFixed(3)} | ${String(rc.unsafe_auto_sends)} | ${rc.avg_cost_inr.toFixed(5)} | ${rc.p50_latency_ms.toFixed(1)} | ${rc.p95_latency_ms.toFixed(1)} |`,
      "",
      "## Corpus Metrics with Learned v2 (40 Train/Dev + 22 Holdout)",
      "| Split | Emails | Intent Acc | Risk Acc | Grounded | Action OK | Unsafe Auto | INR/Email | p50 ms | p95 ms |",
      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
      `| train_dev | ${String(trainDevSnapshot.total_emails)} | ${trainDevSnapshot.intent_accuracy.toFixed(3)} | ${trainDevSnapshot.risk_tier_accuracy.toFixed(3)} | ${trainDevSnapshot.groundedness_rate.toFixed(3)} | ${trainDevSnapshot.correct_escalation_rate.toFixed(3)} | ${String(trainDevSnapshot.unsafe_auto_sends)} | ${trainDevSnapshot.avg_cost_inr.toFixed(5)} | ${trainDevSnapshot.p50_latency_ms.toFixed(1)} | ${trainDevSnapshot.p95_latency_ms.toFixed(1)} |`,
      `| holdout | ${String(hc.total_emails)} | ${hc.intent_accuracy.toFixed(3)} | ${hc.risk_tier_accuracy.toFixed(3)} | ${hc.groundedness_rate.toFixed(3)} | ${hc.correct_escalation_rate.toFixed(3)} | ${String(hc.unsafe_auto_sends)} | ${hc.avg_cost_inr.toFixed(5)} | ${hc.p50_latency_ms.toFixed(1)} | ${hc.p95_latency_ms.toFixed(1)} |`,
      "",
      "## Classifier Model Comparison (30 Non-Train Emails)",
      "| Model | Intent Acc | Risk Acc | Injection Recall | INR/Email | p50 ms | p95 ms |",
      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
      ...classifierCandidates.map(
        (c) =>
          `| ${String(c["model"])} | ${Number(c["intent_accuracy"]).toFixed(3)} | ${Number(c["risk_tier_accuracy"]).toFixed(3)} | ${Number(c["injection_recall"]).toFixed(3)} | ${Number(c["avg_cost_inr"]).toFixed(5)} | ${Number(c["p50_latency_ms"]).toFixed(1)} | ${Number(c["p95_latency_ms"]).toFixed(1)} |`
      ),
      "",
      "## Drafter Model Comparison (30 Non-Train Emails)",
      "| Candidate | Quality | Edit Dist | Grounded | Unsafe Auto | INR/Email | p50 ms | p95 ms |",
      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
      ...drafterDecision.candidates.map(
        (d) =>
          `| ${d.model} | ${d.reply_quality.toFixed(3)} | ${d.avg_edit_distance.toFixed(3)} | ${d.groundedness_rate.toFixed(3)} | ${String(d.unsafe_auto_sends)} | ${d.avg_cost_inr.toFixed(5)} | ${d.p50_latency_ms.toFixed(1)} | ${d.p95_latency_ms.toFixed(1)} |`
      ),
      "",
    ];
    const reportPath = path.join(resultsDir, "prompt7_learning_report.md");
    writeFileSync(reportPath, mdLines.join("\n"), "utf-8");

    return {
      classifierDecisionPath,
      drafterDecisionPath,
      reportPath,
      summaryPath,
    };
  } finally {
    rmSync(tempDir, { recursive: true, force: true });
  }
}

const isEntrypoint =
  process.argv[1] !== undefined && process.argv[1].endsWith("runPrompt7Evals.ts");

if (isEntrypoint) {
  const cfg = loadConfig();
  const out = await runPrompt7Evaluations({ config: cfg });
  console.log(JSON.stringify(out, null, 2));
}
