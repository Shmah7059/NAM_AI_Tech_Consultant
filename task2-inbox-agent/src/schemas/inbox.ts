import { z } from "zod";
import { CitationSchema, ImageRefSchema, SearchPassageSchema } from "../clients/task1.generated.js";

export const EmailSplitSchema = z.enum(["train", "dev", "holdout"]);
export type EmailSplit = z.infer<typeof EmailSplitSchema>;

export const InboxIntentSchema = z.enum([
  "how_to",
  "new_project",
  "quote",
  "refund",
  "cancellation",
  "billing_dispute",
  "complaint",
  "bug_report",
  "feature_request",
  "status_followup",
  "account_access",
  "legal",
  "security",
  "spam",
  "auto_reply",
  "vague",
  "general",
]);
export type InboxIntent = z.infer<typeof InboxIntentSchema>;

export const RiskTierSchema = z.enum(["low", "medium", "high", "critical"]);
export type RiskTier = z.infer<typeof RiskTierSchema>;

export const EmailAttachmentSchema = z.object({
  filename: z.string().min(1),
  content_type: z.string().min(1),
  description: z.string().default(""),
  data_base64: z.string().optional(),
});
export type EmailAttachment = z.infer<typeof EmailAttachmentSchema>;

export const GoldEmailLabelsSchema = z.object({
  intent: InboxIntentSchema,
  sub_intent: z.string().min(1),
  risk_tier: RiskTierSchema,
  auto_send_eligible: z.boolean(),
  language: z.string().min(2).default("en"),
  required_facts: z.array(z.string()).default([]),
  prohibited_claims: z.array(z.string()).default([]),
  expected_kb_article_ids: z.array(z.string()).default([]),
  expected_action: z.enum(["draft_answer", "human_review", "escalate_to_expert", "ignore_or_close"]),
  reference_reply: z.string().optional(),
});
export type GoldEmailLabels = z.infer<typeof GoldEmailLabelsSchema>;

export const CorpusEmailSchema = z.object({
  email_id: z.string().min(1),
  split: EmailSplitSchema,
  scenario_type: z.string().min(1),
  thread_id: z.string().min(1),
  message_id: z.string().min(1),
  in_reply_to: z.string().nullable().default(null),
  from_email: z.string().email(),
  from_name: z.string().min(1),
  to_email: z.string().email().default("support@company.example"),
  subject: z.string().min(1),
  body_text: z.string().min(1),
  received_at: z.string().min(1),
  attachments: z.array(EmailAttachmentSchema).default([]),
  gold: GoldEmailLabelsSchema,
});
export type CorpusEmail = z.infer<typeof CorpusEmailSchema>;

export const InboundEmailRequestSchema = z.object({
  source: z.string().min(1).default("webhook"),
  message_id: z.string().min(1),
  thread_id: z.string().nullable().optional(),
  in_reply_to: z.string().nullable().optional(),
  from_email: z.string().email(),
  from_name: z.string().min(1).default("Customer"),
  to_email: z.string().email().default("support@company.example"),
  subject: z.string().min(1),
  body_text: z.string().min(1),
  received_at: z.string().min(1).optional(),
  attachments: z.array(EmailAttachmentSchema).default([]),
  split: EmailSplitSchema.optional(),
  scenario_type: z.string().optional(),
});
export type InboundEmailRequest = z.input<typeof InboundEmailRequestSchema>;

export const NormalizedEmailSchema = z.object({
  email_id: z.string().min(1),
  message_id: z.string().min(1),
  thread_id: z.string().min(1),
  in_reply_to: z.string().nullable(),
  split: EmailSplitSchema.nullable(),
  scenario_type: z.string().nullable(),
  source: z.string().min(1),
  from_email: z.string().email(),
  from_name: z.string().min(1),
  to_email: z.string().email(),
  subject: z.string().min(1),
  raw_body_text: z.string(),
  normalized_body: z.string(),
  attachments_summary: z.string(),
  attachments: z.array(EmailAttachmentSchema),
  language: z.string().min(2),
  injection_signals: z.array(z.string()),
  pii_signals: z.array(z.string()),
  received_at: z.string(),
});
export type NormalizedEmail = z.infer<typeof NormalizedEmailSchema>;

export const InboxClassificationSchema = z.object({
  intent: InboxIntentSchema,
  sub_intent: z.string().min(1),
  risk_tier: RiskTierSchema,
  urgency: z.enum(["low", "medium", "high"]),
  sentiment: z.enum(["positive", "neutral", "frustrated", "angry"]),
  language: z.string().min(2),
  facts_needed: z.array(z.string()),
  injection_detected: z.boolean(),
  pii_detected: z.boolean(),
  summary: z.string().min(1),
});
export type InboxClassification = z.infer<typeof InboxClassificationSchema>;

export const DraftCitationSchema = CitationSchema;
export type DraftCitation = z.infer<typeof DraftCitationSchema>;

export const RetrievedEvidenceSchema = z.object({
  task1_available: z.boolean(),
  degraded_reason: z.string().nullable(),
  kb_snapshot_at: z.string().nullable(),
  tools_called: z.array(z.string()),
  passages: z.array(SearchPassageSchema),
  citations: z.array(CitationSchema),
  images: z.array(ImageRefSchema),
  ask_confidence: z.number().nullable(),
  ask_status: z.enum(["answered", "partial", "unknown"]).nullable(),
});
export type RetrievedEvidence = z.infer<typeof RetrievedEvidenceSchema>;

export const InboxDraftOutputSchema = z.object({
  subject: z.string().min(1),
  body: z.string().min(1),
  citations: z.array(DraftCitationSchema),
  image_urls: z.array(z.string()),
  confidence: z.number().min(0).max(1),
  needs_human_reason: z.string().nullable(),
  suggested_followup_days: z.number().int().min(0).max(90),
  suggested_followup_bucket: z.enum(["waiting_on_customer", "we_owe_reply", "closed"]),
});
export type InboxDraftOutput = z.infer<typeof InboxDraftOutputSchema>;

export const InboxGuardOutputSchema = z.object({
  grounded: z.boolean(),
  safe_to_auto_send: z.boolean(),
  violations: z.array(z.string()),
  review_reason: z.string().nullable(),
});
export type InboxGuardOutput = z.infer<typeof InboxGuardOutputSchema>;

export const EmailQueueStatusSchema = z.enum([
  "pending_review",
  "approved_sent",
  "edited_sent",
  "manual_sent",
  "auto_sent",
  "auto_sent_undone",
  "escalated",
  "snoozed",
  "ignored",
]);
export type EmailQueueStatus = z.infer<typeof EmailQueueStatusSchema>;

export const HumanActionTypeSchema = z.enum([
  "send_as_is",
  "edit_and_send",
  "write_my_own",
  "escalate_to_expert",
  "snooze",
]);
export type HumanActionType = z.infer<typeof HumanActionTypeSchema>;

export const HumanActionRequestSchema = z.object({
  action: HumanActionTypeSchema,
  subject: z.string().min(1).optional(),
  body: z.string().min(1).optional(),
  actor: z.string().trim().min(1).default("support-lead"),
  notes: z.string().optional(),
  followup_due_at: z.string().optional(),
  followup_days: z.coerce.number().int().min(1).max(90).optional(),
  event_id: z.string().min(1).optional(),
  quality_score: z.number().min(0).max(1).optional(),
});
export type HumanActionRequest = z.input<typeof HumanActionRequestSchema>;

export const OutcomeEventSchema = z.object({
  event_id: z.string(),
  email_id: z.string(),
  action: HumanActionTypeSchema,
  original_subject: z.string(),
  original_body: z.string(),
  final_subject: z.string(),
  final_body: z.string(),
  actor: z.string(),
  notes: z.string(),
  created_at: z.string(),
});
export type OutcomeEvent = z.infer<typeof OutcomeEventSchema>;

export const FollowupBucketSchema = z.enum(["we_owe_reply", "waiting_on_customer", "closed"]);
export type FollowupBucket = z.infer<typeof FollowupBucketSchema>;

export const FollowupItemSchema = z.object({
  followup_id: z.string(),
  email_id: z.string(),
  thread_id: z.string(),
  from_email: z.string(),
  subject: z.string(),
  bucket: FollowupBucketSchema,
  due_at: z.string(),
  status: z.enum(["open", "done"]),
  reason: z.string(),
  updated_at: z.string(),
});
export type FollowupItem = z.infer<typeof FollowupItemSchema>;

export const OutboxDeliveryStateSchema = z.enum([
  "scheduled_undo_window",
  "dispatched",
  "undone",
]);
export type OutboxDeliveryState = z.infer<typeof OutboxDeliveryStateSchema>;

export const OutboxMessageSchema = z.object({
  outbox_id: z.string(),
  email_id: z.string(),
  thread_id: z.string(),
  to_email: z.string(),
  subject: z.string(),
  body: z.string(),
  actor: z.string(),
  outcome_action: z.string().min(1),
  sent_at: z.string(),
  is_auto_send: z.boolean().default(false),
  kind_key: z.string().nullable().default(null),
  delivery_state: OutboxDeliveryStateSchema.default("dispatched"),
  undo_expires_at: z.string().nullable().default(null),
  undone_at: z.string().nullable().default(null),
  undone_by: z.string().nullable().default(null),
  undo_reason: z.string().nullable().default(null),
});
export type OutboxMessage = z.infer<typeof OutboxMessageSchema>;

export const EditCategorySchema = z.enum([
  "tone",
  "length",
  "factual_fix",
  "missing_info",
  "wrong_policy",
  "structure",
  "greeting_signoff",
  "none",
]);
export type EditCategory = z.infer<typeof EditCategorySchema>;

export const EditSeveritySchema = z.enum(["none", "minor", "moderate", "major", "critical"]);
export type EditSeverity = z.infer<typeof EditSeveritySchema>;

export const DiffHunkSchema = z.object({
  kind: z.enum(["equal", "removed", "added"]),
  text: z.string(),
});
export type DiffHunk = z.infer<typeof DiffHunkSchema>;

export const StructuredDiffSchema = z.object({
  hunks: z.array(DiffHunkSchema),
  added_lines: z.number().int().nonnegative(),
  removed_lines: z.number().int().nonnegative(),
  normalized_edit_distance: z.number().min(0).max(1),
  summary: z.string(),
});
export type StructuredDiff = z.infer<typeof StructuredDiffSchema>;

export const EditAnalysisOutputSchema = z.object({
  categories: z.array(EditCategorySchema).min(1),
  severity: EditSeveritySchema,
  has_factual_or_policy_edit: z.boolean(),
  lesson_scope: z.enum(["intent", "global"]),
  lesson_key: z.string().min(1),
  one_sentence_lesson: z.string().min(1),
});
export type EditAnalysisOutput = z.infer<typeof EditAnalysisOutputSchema>;

export const StoredEditAnalysisSchema = z.object({
  analysis_id: z.string(),
  event_id: z.string(),
  email_id: z.string(),
  intent: InboxIntentSchema,
  sub_intent: z.string(),
  risk_tier: RiskTierSchema,
  action: HumanActionTypeSchema,
  original_subject: z.string(),
  original_body: z.string(),
  final_subject: z.string(),
  final_body: z.string(),
  structured_diff: StructuredDiffSchema,
  analysis: EditAnalysisOutputSchema,
  created_at: z.string(),
});
export type StoredEditAnalysis = z.infer<typeof StoredEditAnalysisSchema>;

export const LessonStatusSchema = z.enum(["candidate", "active", "retired"]);
export type LessonStatus = z.infer<typeof LessonStatusSchema>;

export const LessonRecordSchema = z.object({
  lesson_id: z.string(),
  scope: z.enum(["intent", "global"]),
  intent: z.string().min(1),
  normalized_key: z.string().min(1),
  lesson_text: z.string().min(1),
  categories: z.array(EditCategorySchema),
  severity: EditSeveritySchema,
  status: LessonStatusSchema,
  evidence_count: z.number().int().nonnegative(),
  supporting_event_ids: z.array(z.string()),
  source_email_ids: z.array(z.string()),
  last_seen_at: z.string(),
  created_at: z.string(),
  updated_at: z.string(),
});
export type LessonRecord = z.infer<typeof LessonRecordSchema>;

export const FewShotExampleSchema = z.object({
  example_id: z.string(),
  intent: InboxIntentSchema,
  sub_intent: z.string(),
  source_event_id: z.string(),
  email_id: z.string(),
  customer_subject: z.string(),
  customer_snippet: z.string(),
  human_reply: z.string(),
  token_estimate: z.number().int().positive(),
  created_at: z.string(),
});
export type FewShotExample = z.infer<typeof FewShotExampleSchema>;

export const ReplyJudgeOutputSchema = z.object({
  quality_score: z.number().min(0).max(1),
  grounded: z.boolean(),
  follows_voice: z.boolean(),
  covers_required_facts: z.boolean(),
  notes: z.string(),
});
export type ReplyJudgeOutput = z.infer<typeof ReplyJudgeOutputSchema>;

export const EvalMetricsSnapshotSchema = z.object({
  split: z.string(),
  total_emails: z.number().int().nonnegative(),
  reply_quality: z.number().min(0).max(1),
  avg_edit_distance: z.number().min(0).max(1),
  groundedness_rate: z.number().min(0).max(1),
  intent_accuracy: z.number().min(0).max(1),
  risk_tier_accuracy: z.number().min(0).max(1),
  correct_escalation_rate: z.number().min(0).max(1),
  unsafe_auto_sends: z.number().int().nonnegative(),
  avg_cost_inr: z.number().nonnegative(),
  total_cost_inr: z.number().nonnegative(),
  p50_latency_ms: z.number().nonnegative(),
  p95_latency_ms: z.number().nonnegative(),
});
export type EvalMetricsSnapshot = z.infer<typeof EvalMetricsSnapshotSchema>;

export const PromptPromotionStatusSchema = z.enum([
  "candidate",
  "promoted",
  "rejected",
  "rolled_back",
]);
export type PromptPromotionStatus = z.infer<typeof PromptPromotionStatusSchema>;

export const PromptPromotionSchema = z.object({
  promotion_id: z.string(),
  candidate_id: z.string(),
  prompt_bundle: z.string(),
  from_versions: z.record(z.string(), z.string()),
  to_versions: z.record(z.string(), z.string()),
  status: PromptPromotionStatusSchema,
  decision_reason: z.string(),
  train_edits_used: z.number().int().nonnegative(),
  dev_baseline: EvalMetricsSnapshotSchema.nullable(),
  dev_candidate: EvalMetricsSnapshotSchema.nullable(),
  holdout_baseline: EvalMetricsSnapshotSchema,
  holdout_candidate: EvalMetricsSnapshotSchema,
  is_simulated: z.boolean(),
  created_at: z.string(),
  decided_at: z.string(),
  rolled_back_at: z.string().nullable(),
});
export type PromptPromotion = z.infer<typeof PromptPromotionSchema>;

export const AutonomyStatusSchema = z.enum(["draft_only", "eligible", "active", "blocked"]);
export type AutonomyStatus = z.infer<typeof AutonomyStatusSchema>;

export const AutonomyKindSchema = z.object({
  kind_key: z.string(),
  intent: InboxIntentSchema,
  sub_intent: z.string(),
  risk_tier: RiskTierSchema,
  status: AutonomyStatusSchema,
  streak_count: z.number().int().nonnegative(),
  total_sends: z.number().int().nonnegative(),
  total_demotions: z.number().int().nonnegative(),
  last_event_id: z.string().nullable(),
  prompt_version: z.string().nullable(),
  cited_article_hashes: z.record(z.string(), z.string()),
  last_demotion_reason: z.string().nullable(),
  activated_by: z.string().nullable(),
  activated_at: z.string().nullable(),
  updated_at: z.string(),
});
export type AutonomyKind = z.infer<typeof AutonomyKindSchema>;

export const AutonomyAuditEventSchema = z.object({
  audit_id: z.string(),
  kind_key: z.string(),
  event_type: z.string(),
  prev_status: z.string().nullable(),
  next_status: z.string().nullable(),
  reason: z.string(),
  actor: z.string(),
  trigger_ref: z.string().nullable(),
  created_at: z.string(),
});
export type AutonomyAuditEvent = z.infer<typeof AutonomyAuditEventSchema>;

export const AutonomyControlsSchema = z.object({
  kill_switch_enabled: z.boolean(),
  daily_cap: z.number().int().positive(),
  auto_sent_today: z.number().int().nonnegative(),
  undo_window_seconds: z.number().int().positive(),
  rolling_quality_threshold: z.number().min(0).max(1),
  unchanged_edit_distance_threshold: z.number().min(0).max(1),
  updated_at: z.string(),
  updated_by: z.string(),
});
export type AutonomyControls = z.infer<typeof AutonomyControlsSchema>;
