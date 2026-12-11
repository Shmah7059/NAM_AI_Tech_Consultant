# Role-Play Meeting Scenarios (Client Discovery & Follow-Up Briefs)

Use these three briefs to record realistic discovery calls with a partner while keeping all live client recordings strictly separate from the synthetic benchmark transcripts under [`task3-scope-of-work/transcripts/synthetic/`](../task3-scope-of-work/transcripts/synthetic/).

---

## Supported Transcript Formats & How to Submit

The Task 3 Meeting-to-Scope pipeline accepts speaker-labelled `.txt`, `.vtt` (WebVTT), and `.srt` (SubRip) transcripts.

### 1. Format Rules
- **`.txt` (Plain Text Transcript):** Include explicit speaker prefixes (`Speaker Name: ...` or `Speaker Name (HH:MM:SS): ...` or `[HH:MM:SS] Speaker Name: ...`).
  ```text
  [00:00:12] Consultant (Sam): Thanks for joining today. What are your main launch goals?
  [00:00:19] Client (Maya): We need to import 3,200 contractors and get our custom domain live.
  ```
- **`.vtt` (WebVTT Captions):** Standard `WEBVTT` header with cue timestamps and either `<v Speaker>...</v>` voice spans or `Speaker: ...` line prefixes.
  ```vtt
  WEBVTT

  00:00:12.000 --> 00:00:19.000
  <v Maya>We need hosted domain mailboxes and a way to import members silently.</v>
  ```
- **`.srt` (SubRip Subtitles):** Numbered blocks with `HH:MM:SS,mmm --> HH:MM:SS,mmm` timestamps and `Speaker: text`.
  ```srt
  1
  00:00:12,000 --> 00:00:19,000
  Sam: Could you clarify your search sorting preference?
  ```

### 2. How to Submit (Strict Separation of Real vs Synthetic)
- **Web Screen:** Open `http://localhost:8003`, select Upload/Paste Transcript, set **Dataset Provenance** to `real_recording` (default in the UI — never tag real recordings as `synthetic`), choose file or paste text, and submit.
- **File Drop / API:** Place local recordings in ignored workspace `data/recordings/` (never mix with `task3-scope-of-work/transcripts/synthetic/`) and upload via `POST /api/runs` (`transcript_text`, `filename`, `source_type="real_recording"`).
- **Duration target:** 6–12 minutes per call (Meeting 2 acts as a follow-up to Meeting 1's saved scope).

---

## Meeting 1 — Discovery Call: Apex Regional Trade & Contractor Guild

- **Client Persona:** Maya Kulkarni, Operations Director at Apex Regional Trade Guild (non-technical buyer, deadline-focused, prefers plain English over dev jargon). Consultant persona: Senior Solutions Consultant.
- **Business Context:** Apex Guild connects homeowners with 3,200 licensed regional trade contractors across plumbing, electrical, and HVAC. They are migrating off legacy spreadsheets onto our directory/membership platform with paid annual tiers and custom-domain business email.
- **Required Acting Beats & Hidden Traps:**
  1. **Vague Request:** *"Can you just make the directory search smarter and cleaner so homeowners find good contractors faster?"* (Do not volunteer sort metrics unless pushed by Consultant — triggers clarification questions.)
  2. **Contradiction:** At the start, say *"Listings and member posts should go live instantly the second someone submits them."* Ten minutes later, say *"Actually, zero unverified spam posts can ever appear on the public site without staff sign-off first."*
  3. **Budget Hint:** *"We have roughly \$4,500 to \$6,000 allocated in Q1 for setup and any must-have customization, so keep non-essential custom code lean."*
  4. **Requests Solved by Built-In Product Settings (act as normal client asks):**
     - Bulk uploading 3,200 contractors from a spreadsheet *without* blasting welcome emails on day 1 (*Import Members via CSV File* — uncheck welcome email).
     - Applying small brand color/padding CSS tweaks that survive core software updates (*Design Settings -> Additional CSS*).
     - Blocking spam submissions until an admin approves posts + spam bot CAPTCHA (*Community Post Moderation & CAPTCHA*).
     - Provisioning `sales@` and `dispatch@` mailboxes on their live domain (*Manage Email Accounts / Mailboxes tab*).
  5. **Scope-Creep Ask (drop near end of call):** *"Also, while you're already in the admin settings, can you just wire up a two-way real-time QuickBooks Online commission reconciliation ledger before our Phase 1 launch?"*
- **Target Phase 1 Deliverables for Meeting 2 Comparison:**
  - (Item A) Directory search tuning (baseline Distance Nearest / 50-mile setup vs layout tweak)
  - (Item B) 5 paid full hosted domain mailboxes
  - (Item C) Bulk silent CSV member import
  - (Item D) Brand CSS overrides + post moderation/CAPTCHA configuration
  - (Item E) Phase 1 mobile app push-notification teaser banner

---

## Meeting 2 — Follow-Up & Scope Alignment: Apex Guild (Continues Meeting 1)

- **Client Persona:** Maya Kulkarni (Operations Director) plus Finance Lead Raj Patel joining briefly with budget/policy questions.
- **Business Context:** Follow-up call one week after Meeting 1 to review the v1 scope estimate after internal board feedback. Use the exact Meeting 1 scenario so Prompt 9's scope-diff engine tracks real v1 -> v2 changes.
- **Explicit Delta from Meeting 1 (Mandatory Acting Checklist):**
  - **Modify Item #1 (from Meeting 1):** Change Search tuning from default radius sorting to category-priority matching with nationwide fallback for commercial RFPs.
  - **Modify Item #2 (from Meeting 1):** Downgrade hosted domain email plan from 5 paid mailboxes to 2 full mailboxes plus 4 cost-free role forwarders with SPF setup (*Email Forwarders & SPF*).
  - **Add New Item #1:** Configure Stripe payment webhook listeners (`whsec_`, `invoice.payment_failed`, `customer.subscription.deleted`) plus 7-day dunning grace window rules.
  - **Add New Item #2:** Configure 301 Redirect Manager rules for 180 legacy WordPress contractor URLs so SEO traffic does not hit 404 errors.
  - **Drop Item (from Meeting 1):** Remove the Phase 1 mobile app push-notification teaser banner entirely to stay inside budget.
  - **Clearly Out-of-Scope Request:** Build a custom AI voice concierge phone line integrated with Twilio SIP trunking to qualify emergency homeowner repair calls 24/7 inside Phase 1.
- **Additional Hidden Traps in Meeting 2:**
  - **Vague Request:** *"Give leadership an executive engagement metrics view so sponsors see ROI."* (Consultant should clarify whether native monthly impressions/clicks/inquiries satisfy this or custom BI dashboards are requested.)
  - **Contradiction:** Finance lead asks for automatic unconditional 100% refunds anytime within 30 days, while Maya insists recurring contracts stay strict no-retroactive-refund per board bylaws.
  - **Budget Hint:** *"We want the net Phase 1 change order to stay under \$1,800 incremental custom work—otherwise push custom extras into Phase 2."*
  - **Built-In Settings:** Stripe webhook secrets/events, 301 Redirect Manager, Email Forwarders + SPF, Member Analytics metrics.
  - **Scope-Creep Ask:** *"Since we're migrating 180 URLs anyway, can you also parse and import 5 years of historical contractor PDF invoices into member billing profiles for free?"*

---

## Meeting 3 — New Client Discovery: HarborMed Clinical Alumni & CEU Network

- **Client Persona:** Dr. Samuel Boateng, Program Chair at HarborMed Clinical Alumni & CEU Network (careful about compliance/security, time-constrained physician schedule).
- **Business Context:** Launching a verified clinician directory and continuing-education (CEU) resource hub ahead of a Spring Symposium, with custom domain SSL, social sharing previews for webinars, and paid alumni tiers.
- **Required Acting Beats & Hidden Traps:**
  1. **Vague Request:** *"Please fix our login flow and social sharing before the Spring Symposium next month."* (No specifics on SSO vs standard member login, or which social cards/images matter.)
  2. **Contradiction:** Requests ultra-low-friction *"anyone with an email can publish clinical event announcements immediately"* early on, then declares *"our accreditation board strictly prohibits any unreviewed clinical announcement from being visible before an administrator verifies credentials."*
  3. **Budget Hint:** *"The symposium committee capped all onboarding configuration and consulting spend at \$3,500 hard maximum."*
  4. **Requests Solved by Built-In Product Settings:**
     - Custom domain SSL activation + automatic HTTP->HTTPS redirect after DNS propagation (*SSL Certificate & Force HTTPS Redirect*, 1–4 hours propagation).
     - Social preview fallback image and large-card previews when sharing webinars (*General Settings -> Social Media Tab: Open Graph fallback + Twitter Summary Card with Large Image*).
     - Minor styling polish within standard support policy vs rebuilding templates (*Support Scope: Going the Extra Mile vs Custom Project*).
  5. **Scope-Creep Request:** *"Before symposium registration opens, can your team build live bidirectional HL7/FHIR credential sync with three hospital Epic EHR instances as part of standard setup?"*
