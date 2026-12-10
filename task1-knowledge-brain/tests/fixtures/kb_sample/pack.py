from __future__ import annotations

import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw

from app.crawl.db import CrawlDatabase, ImageRecord
from app.crawl.parser import parse_html_page
from app.memory.vision import FixtureVisionClient, ImageCaptionOutput


@dataclass(frozen=True)
class FixtureArticleSpec:
    article_id: str
    slug: str
    title: str
    category: str
    folder: str
    updated_at: str
    body_html: str
    screenshot_filename: str | None = None
    screenshot_labels: tuple[str, ...] = ()
    screenshot_heading: str = ""
    screenshot_caption: ImageCaptionOutput | None = None
    decorative_icon: bool = False


def _render_ui_screenshot(title: str, labels: tuple[str, ...]) -> bytes:
    """Create a real non-tiny PNG screenshot with legible UI labels for tests & fixtures."""
    img = Image.new("RGB", (640, 360), (244, 246, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle([16, 16, 624, 64], fill=(28, 52, 92))
    draw.text((28, 32), title[:60], fill=(255, 255, 255))
    y = 88
    for label in labels:
        draw.rectangle([28, y, 608, y + 40], outline=(180, 192, 210), fill=(255, 255, 255))
        draw.text((40, y + 12), label[:72], fill=(20, 30, 45))
        y += 52
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _render_small_icon() -> bytes:
    img = Image.new("RGB", (20, 20), (200, 200, 200))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _wrap_bd_article_html(spec: FixtureArticleSpec) -> str:
    url = f"https://support.brilliantdirectories.com/support/solutions/articles/{spec.article_id}-{spec.slug}"
    img_tag = ""
    if spec.screenshot_filename:
        img_tag = (
            f'<p><img src="https://cdn.example.invalid/fixtures/{spec.screenshot_filename}" '
            f'alt="{spec.title} screen" width="640" height="360" /></p>'
        )
    deco_tag = ""
    if spec.decorative_icon:
        deco_tag = (
            '<p><img src="/assets/ui-icon-arrow.png" alt="arrow icon" width="20" height="20" /></p>'
        )

    return (
        "<!DOCTYPE html><html><head>"
        f"<title>{spec.title} | BD Support</title>"
        f'<meta property="article:modified_time" content="{spec.updated_at}" />'
        "</head><body>"
        '<div class="breadcrumb">'
        '<a href="/support/solutions">Solution home</a>'
        f'<a href="/support/solutions/100">{spec.category}</a>'
        f'<a href="/support/solutions/folders/200">{spec.folder}</a>'
        f'<a href="{url}">{spec.title}</a>'
        "</div>"
        '<article id="article-body">'
        f'<h1 class="post-title heading">{spec.title}</h1>'
        f"{spec.body_html}"
        f"{img_tag}"
        f"{deco_tag}"
        "</article>"
        '<footer class="footer">Ignored Support Footer</footer>'
        "</body></html>"
    )


def get_fixture_articles() -> list[FixtureArticleSpec]:
    """Return 14 multi-section help-center articles + UI screenshot metadata."""
    return [
        FixtureArticleSpec(
            article_id="5000558363",
            slug="emails-email-accounts",
            title="Emails: Managing Domain Mailboxes",
            category="Section: Emails",
            folder="Email Accounts",
            updated_at="2026-10-13T14:46:38Z",
            body_html=(
                "<h2>Overview</h2>"
                "<p>Hosted mailboxes allow your team to send and receive messages using your "
                "organization domain rather than a free webmail address. Before provisioning "
                "individual accounts, ensure DNS records point cleanly to your portal.</p>"
                "<h2>Provisioning New Accounts</h2>"
                "<p>Administrators manage mailbox allocation and domain verification directly "
                "inside the email console shown in the visual guide below. Once DNS ownership "
                "is verified, new addresses activate within minutes and enforce standard TLS "
                "transport security for inbound and outbound mail delivery.</p>"
            ),
            screenshot_filename="img_mailboxes.png",
            screenshot_heading="Provisioning New Accounts",
            screenshot_labels=(
                "Tab: Mailboxes | Forwarders | Catch-All",
                "Button: Connect Live Domain",
                "Mailbox Storage Quota: 2048 MB",
                "Badge: DKIM Verified",
            ),
            screenshot_caption=ImageCaptionOutput(
                what_it_shows=(
                    "Manage Email Accounts screen showing domain verification "
                    "controls and mailbox storage limit."
                ),
                ui_elements_and_labels=[
                    "Mailboxes Tab",
                    "Forwarders Tab",
                    "Catch-All Tab",
                    "Button: Connect Live Domain",
                    "DKIM Verified Badge",
                ],
                visible_text=(
                    "Mailboxes | Forwarders | Catch-All | Connect Live Domain | "
                    "Quota: 2048 MB | DKIM Verified"
                ),
                steps_or_settings_shown=[
                    "Open the Mailboxes tab",
                    "Click Connect Live Domain before adding accounts",
                    "Default mailbox quota displays 2048 MB",
                ],
                questions_this_image_answers=[
                    "Which button attaches a live domain in Manage Email Accounts?",
                    "What mailbox storage quota limit is visible on the Mailboxes tab?",
                    "Where is the Catch-All tab located?",
                ],
                is_decorative=False,
                confidence=0.96,
            ),
        ),
        FixtureArticleSpec(
            article_id="5000558389",
            slug="settings-general-settings-social-media-tab",
            title="General Settings: Social Sharing & Open Graph",
            category="General Settings",
            folder="Integrations",
            updated_at="2026-11-06T11:11:29Z",
            body_html=(
                "<h2>Social Preview Metadata</h2>"
                "<p>When visitors share directory pages or member listings across social networks, "
                "Open Graph tags control the preview title, description, and fallback graphic. "
                "Configure site-wide social defaults inside General Settings so every shared link "
                "renders a branded card consistently.</p>"
                "<h2>Card Format Options</h2>"
                "<p>Select your preferred preview layout and automatic publishing toggles from the "
                "configuration panel pictured below. Changes take effect immediately for newly "
                "scraped URLs once social platform caches refresh.</p>"
            ),
            screenshot_filename="img_social.png",
            screenshot_heading="Card Format Options",
            screenshot_labels=(
                "Upload: Open Graph Fallback Image",
                "Dropdown: Twitter Card Mode = Summary Large Image",
                "Toggle: Auto-Share Published Posts",
            ),
            screenshot_caption=ImageCaptionOutput(
                what_it_shows=(
                    "Social Media Tab settings panel showing Open Graph graphic "
                    "upload and Twitter Card selector."
                ),
                ui_elements_and_labels=[
                    "Open Graph Fallback Image Upload",
                    "Twitter Card Mode Dropdown",
                    "Auto-Share Published Posts Toggle",
                ],
                visible_text=(
                    "Open Graph Fallback Image | Twitter Card Mode: Summary Large Image | "
                    "Auto-Share Published Posts"
                ),
                steps_or_settings_shown=[
                    "Set Twitter Card Mode to Summary Large Image",
                    "Upload Open Graph Fallback Image",
                ],
                questions_this_image_answers=[
                    "What Twitter Card mode dropdown option is selected in Social Media Tab?",
                    "Where do you upload the Open Graph Fallback Image?",
                    "How do you enable Auto-Share Published Posts?",
                ],
                is_decorative=False,
                confidence=0.95,
            ),
        ),
        FixtureArticleSpec(
            article_id="5000558475",
            slug="how-to-import-members-via-csv-file",
            title="How To Import Members Via CSV File",
            category="Member Management",
            folder="Imports & Exports",
            updated_at="2026-10-20T08:00:00Z",
            body_html=(
                "<h2>Preparing Your Spreadsheet</h2>"
                "<p>Bulk member onboarding uses UTF-8 comma-separated spreadsheets containing "
                "member email, full name, membership plan ID, and account status columns. Always "
                "test with a five-row sample spreadsheet first to confirm column encoding.</p>"
                "<h2>Running the Import Wizard</h2>"
                "<p>Upload your spreadsheet through the admin import wizard and "
                "review field mapping "
                "options shown in the tool screen below before finalizing bulk creation.</p>"
            ),
            screenshot_filename="img_csv_map.png",
            screenshot_heading="Running the Import Wizard",
            screenshot_labels=(
                "Dropdown: Column Mapper",
                "Checkbox: Send Welcome Email (Unchecked)",
                "Button: Validate CSV Before Import",
            ),
            screenshot_caption=ImageCaptionOutput(
                what_it_shows=(
                    "Member CSV import mapper screen showing email notification "
                    "checkbox and validation button."
                ),
                ui_elements_and_labels=[
                    "Column Mapper Dropdown",
                    "Checkbox: Send Welcome Email",
                    "Button: Validate CSV Before Import",
                ],
                visible_text=(
                    "Column Mapper | Send Welcome Email [unchecked] | Validate CSV Before Import"
                ),
                steps_or_settings_shown=[
                    "Uncheck Send Welcome Email to skip onboarding notifications",
                    "Click Validate CSV Before Import before committing rows",
                ],
                questions_this_image_answers=[
                    "Which checkbox prevents sending welcome emails during CSV import?",
                    "What button checks spreadsheet errors before importing members?",
                    "How are CSV columns matched to member fields?",
                ],
                is_decorative=False,
                confidence=0.94,
            ),
        ),
        FixtureArticleSpec(
            article_id="5000567728",
            slug="how-do-i-cancel-payment-subscriptions-orders",
            title="Canceling Payment Subscriptions & Billing Orders",
            category="Section: Finance",
            folder="Subscriptions",
            updated_at="2026-11-18T16:20:00Z",
            body_html=(
                "<h2>Stopping Recurring Billing</h2>"
                "<p>Administrators and billing managers can terminate recurring membership charges "
                "at any time from the member billing ledger. Canceling an active plan halts "
                "future automatic gateway invoices at the end of the current cycle.</p>"
                "<h2>Refund & Cancellation Policy</h2>"
                "<p>Stopping a recurring plan prevents renewal charges without issuing "
                "a retroactive refund for prior settled invoices; partial or full refunds must be "
                "approved separately by billing staff via the actions panel below.</p>"
            ),
            screenshot_filename="img_cancel_sub.png",
            screenshot_heading="Refund & Cancellation Policy",
            screenshot_labels=(
                "Path: Transaction History > Actions > End Subscription",
                "Modal Option: Retain Member Data",
                "Status Badge: Cancellation Pending",
            ),
            screenshot_caption=ImageCaptionOutput(
                what_it_shows=(
                    "Subscription cancellation confirmation modal inside Transaction History."
                ),
                ui_elements_and_labels=[
                    "Actions > End Subscription",
                    "Retain Member Data Checkbox",
                    "Cancellation Pending Badge",
                ],
                visible_text=(
                    "Transaction History > Actions > End Subscription | "
                    "Retain Member Data | Cancellation Pending"
                ),
                steps_or_settings_shown=[
                    "Open Transaction History > Actions > End Subscription",
                    "Select Retain Member Data to preserve directory profile records",
                ],
                questions_this_image_answers=[
                    "Which modal option preserves profile records when ending a subscription?",
                    "Where is the End Subscription action located in Transaction History?",
                    "What status badge appears after terminating a subscription?",
                ],
                is_decorative=False,
                confidence=0.96,
            ),
        ),
        FixtureArticleSpec(
            article_id="5000662041",
            slug="how-search-result-ordering-and-distance-sorting-work",
            title="Search Result Ordering and Distance Sorting",
            category="General Settings",
            folder="Search Configuration",
            updated_at="2026-11-22T09:15:00Z",
            body_html=(
                "<h2>Ranking Priority & Featured Listings</h2>"
                "<p>Directory search ranks matching members using membership plan priority tiers, "
                "geographic proximity to the searched postal code, and profile quality. Higher "
                "membership tiers appear above basic listings when tier sorting is enabled.</p>"
                "<h2>Built-In Search Filter Controls</h2>"
                "<p>Administrators can adjust matching strictness and geographic bounds natively "
                "without custom engineering by updating the search controls pictured below.</p>"
            ),
            screenshot_filename="img_search_sort.png",
            screenshot_heading="Built-In Search Filter Controls",
            screenshot_labels=(
                "Dropdown: Default Sort = Distance Nearest",
                "Toggle: Strict Keyword Matching = ON",
                "Slider: Default Radius 50 Miles",
            ),
            screenshot_caption=ImageCaptionOutput(
                what_it_shows=(
                    "Built-in Search Settings screen displaying sort order, "
                    "strict keyword toggle, and radius slider."
                ),
                ui_elements_and_labels=[
                    "Default Sort Dropdown",
                    "Strict Keyword Matching Toggle",
                    "Default Radius Slider",
                ],
                visible_text=(
                    "Default Sort: Distance Nearest | Strict Keyword Matching: ON | "
                    "Default Radius: 50 Miles"
                ),
                steps_or_settings_shown=[
                    "Set Default Sort to Distance Nearest",
                    "Set Default Radius slider to 50 Miles",
                ],
                questions_this_image_answers=[
                    "What default radius distance is shown on the search slider screenshot?",
                    "How is Strict Keyword Matching configured in search controls?",
                    "Which Default Sort option ranks closest locations first?",
                ],
                is_decorative=False,
                confidence=0.97,
            ),
        ),
        FixtureArticleSpec(
            article_id="5000665570",
            slug="ssl-https-faq",
            title="SSL Certificates & HTTPS Security FAQ",
            category="Domains & DNS",
            folder="Security",
            updated_at="2026-11-10T13:05:00Z",
            body_html=(
                "<h2>Automatic SSL Provisioning</h2>"
                "<p>Every custom domain connected to the platform receives an automated TLS cert "
                "once DNS A-records resolve to the production edge cluster. DNS propagation "
                "completes within one to four hours after registrar updates.</p>"
                "<h2>Enforcing HTTPS Across Pages</h2>"
                "<p>After certificate issuance finishes, review the security status panel below "
                "to ensure mixed HTTP requests redirect cleanly to encrypted URLs.</p>"
            ),
            screenshot_filename="img_ssl_status.png",
            screenshot_heading="Enforcing HTTPS Across Pages",
            screenshot_labels=(
                "Indicator: SSL Certificate Status = Active",
                "Button: Force HTTPS Redirect",
                "Renewal: Auto-Renew Enabled",
            ),
            screenshot_caption=ImageCaptionOutput(
                what_it_shows=(
                    "Domain SSL control panel showing active certificate indicator "
                    "and HTTPS redirect button."
                ),
                ui_elements_and_labels=[
                    "SSL Certificate Status Indicator",
                    "Button: Force HTTPS Redirect",
                    "Auto-Renew Enabled Label",
                ],
                visible_text=(
                    "SSL Certificate Status: Active | Force HTTPS Redirect | Auto-Renew Enabled"
                ),
                steps_or_settings_shown=[
                    "Verify SSL Certificate Status shows Active",
                    "Click Force HTTPS Redirect to encrypt all page traffic",
                ],
                questions_this_image_answers=[
                    "Which button forces encrypted traffic across every page?",
                    "What label indicates whether SSL certificates renew automatically?",
                    "How does the SSL panel confirm an issued certificate?",
                ],
                is_decorative=False,
                confidence=0.95,
            ),
        ),
        FixtureArticleSpec(
            article_id="5000559709",
            slug="how-to-override-and-edit-default-css-stylesheets",
            title="Custom CSS & Styling Overrides",
            category="Section: Developers",
            folder="Design & Styling",
            updated_at="2026-10-29T17:40:00Z",
            body_html=(
                "<h2>Using Custom CSS Rules</h2>"
                "<p>Instead of editing core theme files, add targeted CSS selectors in the portal "
                "appearance editor so platform upgrades never overwrite styling changes. For UI "
                "rounding, style cards via <code>.member-card { border-radius: 12px; }</code>.</p>"
                "<h2>Where Custom Styles Live</h2>"
                "<p>Paste tested stylesheet overrides inside the editor pane highlighted below and "
                "clear site cache before verifying mobile breakpoints.</p>"
            ),
            screenshot_filename="img_css_editor.png",
            screenshot_heading="Where Custom Styles Live",
            screenshot_labels=(
                "Path: Design Settings > Custom CSS/HEAD Tab",
                "Toggle: Minify Inline Stylesheet",
            ),
            screenshot_caption=ImageCaptionOutput(
                what_it_shows=(
                    "Design Settings editor open to the Custom CSS/HEAD Tab with "
                    "style minification toggle."
                ),
                ui_elements_and_labels=[
                    "Design Settings Menu",
                    "Custom CSS/HEAD Tab",
                    "Minify Inline Stylesheet Toggle",
                ],
                visible_text="Design Settings > Custom CSS/HEAD Tab | Minify Inline Stylesheet",
                steps_or_settings_shown=[
                    "Navigate to Design Settings > Custom CSS/HEAD Tab",
                    "Paste CSS overrides and toggle Minify Inline Stylesheet",
                ],
                questions_this_image_answers=[
                    "Under which tab inside Design Settings does the custom CSS editor appear?",
                    "How can inline stylesheets be minified in Design Settings?",
                    "Where do developers paste CSS overrides safely?",
                ],
                is_decorative=False,
                confidence=0.95,
            ),
        ),
        FixtureArticleSpec(
            article_id="5000558373",
            slug="email-forwarders",
            title="Configuring Email Forwarders and Aliases",
            category="Section: Emails",
            folder="Email Accounts",
            updated_at="2026-09-14T10:00:00Z",
            body_html=(
                "<h2>Forwarding Inbound Messages</h2>"
                "<p>Email forwarders route mail sent to role addresses such as sales@ or support@ "
                "directly to one or more external team inboxes without consuming a full mailbox "
                "storage seat. Multiple comma-separated destination addresses are supported.</p>"
                "<h2>SPF and Deliverability Notes</h2>"
                "<p>Always keep SPF records aligned when forwarding external mail so recipient "
                "providers do not quarantine relayed messages as spoofed traffic.</p>"
            ),
        ),
        FixtureArticleSpec(
            article_id="5000619186",
            slug="member-profile-analytics",
            title="Member Profile Analytics & Lead Tracking",
            category="Member Management",
            folder="Reporting",
            updated_at="2026-11-01T15:00:00Z",
            body_html=(
                "<h2>Tracking Engagement Metrics</h2>"
                "<p>Each member listing records monthly profile impressions, website link clicks, "
                "and direct contact inquiries. Analytics help business owners show directory "
                "ROI when pitching premium subscription upgrades.</p>"
                "<h2>Exporting Reporting Data</h2>"
                "<p>Use the reporting toolbar shown below to filter date ranges or export member "
                "activity summaries for client review.</p>"
            ),
            screenshot_filename="img_analytics.png",
            screenshot_heading="Exporting Reporting Data",
            screenshot_labels=(
                "Button: Export CSV Report",
                "Filter: Last 30 Days",
                "KPI Card: Phone Number Clicks",
            ),
            screenshot_caption=ImageCaptionOutput(
                what_it_shows=(
                    "Member analytics dashboard highlighting date range filter and "
                    "phone click metrics."
                ),
                ui_elements_and_labels=[
                    "Export CSV Report Button",
                    "Last 30 Days Filter",
                    "Phone Number Clicks Card",
                ],
                visible_text="Export CSV Report | Last 30 Days | Phone Number Clicks",
                steps_or_settings_shown=[
                    "Select Last 30 Days date filter",
                    "Click Export CSV Report to download stats",
                ],
                questions_this_image_answers=[
                    "Which button exports member analytics data to a spreadsheet?",
                    "Which engagement card tracks visitor clicks on telephone numbers?",
                    "What preset date filter is shown on the analytics screen?",
                ],
                is_decorative=False,
                confidence=0.93,
            ),
        ),
        FixtureArticleSpec(
            article_id="5000649876",
            slug="what-the-support-team-can-help-with",
            title="Support Scope & When Our Team Goes the Extra Mile",
            category="Get Started Here",
            folder="Support Policy",
            updated_at="2026-11-28T09:00:00Z",
            body_html=(
                "<h2>Included Support Guidance</h2>"
                "<p>Standard technical support assists with built-in platform settings, bug fixes, "
                "DNS guidance, and upgrade checks. Support engineers never overwrite custom "
                "client code without explicit written approval.</p>"
                "<h2>Going the Extra Mile</h2>"
                "<p>When a site launch deadline is urgent or a third-party plugin breaks core UX "
                "workflows, senior engineers may inspect minor CSS conflicts or temporary hotfixes "
                "as a one-time courtesy beyond standard ticket scope, while full bespoke feature "
                "development is scoped through a custom project proposal.</p>"
            ),
        ),
        FixtureArticleSpec(
            article_id="5000701001",
            slug="stripe-payment-gateway-webhooks",
            title="Stripe & Payment Gateway Webhooks Setup",
            category="Section: Finance",
            folder="Payment Gateways",
            updated_at="2026-12-02T12:00:00Z",
            body_html=(
                "<h2>Connecting Gateway Notifications</h2>"
                "<p>Webhooks notify the membership ledger whenever asynchronous card renewals "
                "succeed, fail, or enter dunning retries. Configure the webhook URL inside your "
                "Stripe dashboard and paste the verification secret into gateway settings.</p>"
                "<h2>Verifying Signing Secrets</h2>"
                "<p>Consult the gateway setup panel below to verify which webhook events must stay "
                "subscribed and where the signing secret field is entered.</p>"
            ),
            screenshot_filename="img_stripe_webhook.png",
            screenshot_heading="Verifying Signing Secrets",
            screenshot_labels=(
                "Field: Signing Secret (whsec_...)",
                "Subscribed Event: invoice.payment_failed",
                "Subscribed Event: customer.subscription.deleted",
            ),
            screenshot_caption=ImageCaptionOutput(
                what_it_shows=(
                    "Payment gateway webhook setup screen with signing secret format "
                    "and subscribed events."
                ),
                ui_elements_and_labels=[
                    "Signing Secret Field",
                    "Subscribed Events List",
                ],
                visible_text=(
                    "Signing Secret: whsec_... | "
                    "Events: invoice.payment_failed, customer.subscription.deleted"
                ),
                steps_or_settings_shown=[
                    "Paste the whsec_ signing secret from Stripe",
                    "Subscribe to invoice.payment_failed and customer.subscription.deleted",
                ],
                questions_this_image_answers=[
                    "Which Stripe webhook event name and secret prefix appear in the UI?",
                    "What secret prefix is expected in the Stripe Signing Secret field?",
                    "Which subscription deletion webhook event is listed?",
                ],
                is_decorative=False,
                confidence=0.96,
            ),
        ),
        FixtureArticleSpec(
            article_id="5000702002",
            slug="seo-permalink-url-structure-settings",
            title="SEO Permalink Templates & 301 Redirect Manager",
            category="General Settings",
            folder="SEO & URLs",
            updated_at="2026-10-11T14:10:00Z",
            body_html=(
                "<h2>Customizing Listing URL Patterns</h2>"
                "<p>Clean URL slugs improve organic search indexing by embedding member location, "
                "top-level category, and business name tokens into listing permalinks.</p>"
                "<h2>Managing 301 Redirects</h2>"
                "<p>Whenever legacy URLs change after a site migration, upload old-to-new pairs "
                "in the 301 Redirect Manager to preserve search rankings and avoid 404 errors.</p>"
            ),
        ),
        FixtureArticleSpec(
            article_id="5000703003",
            slug="content-moderation-and-spam-prevention",
            title="Content Moderation & Anti-Spam Controls",
            category="Community & Reviews",
            folder="Moderation",
            updated_at="2026-11-25T11:30:00Z",
            body_html=(
                "<h2>Holding Unverified Submissions</h2>"
                "<p>Prevent automated spam reviews and bogus member signups by enabling approval "
                "queues alongside CAPTCHA keys and blocked domain rules. Unverified posts stay "
                "hidden from public pages until an administrator reviews them.</p>"
                "<h2>Moderation Queue Settings</h2>"
                "<p>Review the spam control toggle inside Community settings below.</p>"
            ),
            screenshot_filename="img_moderation.png",
            screenshot_heading="Moderation Queue Settings",
            screenshot_labels=(
                "Tab: Spam Protection",
                "Toggle: Require Moderator Approval = ON",
                "Field: Blocked Keyword List",
            ),
            screenshot_caption=ImageCaptionOutput(
                what_it_shows=(
                    "Spam Protection tab showing moderator pre-approval toggle and "
                    "blocked keyword list."
                ),
                ui_elements_and_labels=[
                    "Spam Protection Tab",
                    "Require Moderator Approval Toggle",
                    "Blocked Keyword List Field",
                ],
                visible_text=(
                    "Spam Protection | Require Moderator Approval: ON | Blocked Keyword List"
                ),
                steps_or_settings_shown=[
                    "Open Spam Protection tab",
                    "Enable Require Moderator Approval",
                ],
                questions_this_image_answers=[
                    "Which toggle holds new reviews until an admin approves them?",
                    "Under what tab is the Blocked Keyword List configured?",
                    "How do you turn on pre-moderation in Spam Protection?",
                ],
                is_decorative=False,
                confidence=0.95,
            ),
        ),
        FixtureArticleSpec(
            article_id="5000704004",
            slug="membership-plan-pricing-proration-rules",
            title="Membership Plan Pricing, Grace Periods & Proration",
            category="Section: Finance",
            folder="Membership Plans",
            updated_at="2026-12-01T10:00:00Z",
            body_html=(
                "<h2>Mid-Cycle Upgrades & Proration</h2>"
                "<p>When a member switches from a lower tier to a higher tier mid-cycle, automatic "
                "proration credits unused days from the original invoice toward the upgrade.</p>"
                "<h2>Dunning & Failed Payment Grace Window</h2>"
                "<p>Failed recurring renewals grant a 7-day grace window while payment retries "
                "run before automatically downgrading the listing to inactive status.</p>"
            ),
            decorative_icon=True,
        ),
    ]


async def populate_fixture_crawl_db(
    *,
    db_path: Path,
    images_dir: Path,
) -> tuple[CrawlDatabase, FixtureVisionClient]:
    """Populate an isolated SQLite DB + SHA-256 image files using the real parser & schema."""
    db = CrawlDatabase(db_path)
    await db.init_schema()
    images_dir.mkdir(parents=True, exist_ok=True)

    specs = get_fixture_articles()
    run_urls: list[tuple[str, Literal["article", "folder", "category", "other"], str | None]] = [
        (
            (
                "https://support.brilliantdirectories.com/support/solutions/articles/"
                f"{s.article_id}-{s.slug}"
            ),
            "article",
            s.updated_at,
        )
        for s in specs
    ]
    await db.create_run(
        run_id="fixture-crawl-01",
        sitemap_url="fixture://kb_sample/sitemap.xml",
        target_limit=len(specs),
        urls=run_urls,
    )

    captions_by_sha: dict[str, ImageCaptionOutput] = {}

    for spec in specs:
        url = (
            f"https://support.brilliantdirectories.com/support/solutions/articles/"
            f"{spec.article_id}-{spec.slug}"
        )
        raw_html = _wrap_bd_article_html(spec)
        content_hash = hashlib.sha256(raw_html.encode("utf-8")).hexdigest()
        await db.mark_page_fetched(
            url=url,
            raw_html=raw_html,
            content_hash=content_hash,
            etag=f'"{content_hash[:12]}"',
            last_modified=spec.updated_at,
            run_id="fixture-crawl-01",
        )
        parsed = parse_html_page(
            url=url,
            html=raw_html,
            kind="article",
            sitemap_lastmod=spec.updated_at,
        )
        await db.mark_page_parsed(
            url=url,
            article_id=parsed.article_id,
            title=parsed.title,
            category=parsed.category,
            folder=parsed.folder,
            markdown=parsed.markdown,
            breadcrumbs=parsed.breadcrumbs,
            updated_at_source=parsed.updated_at,
            run_id="fixture-crawl-01",
        )

        if spec.screenshot_filename and spec.screenshot_caption is not None:
            png_bytes = _render_ui_screenshot(spec.title, spec.screenshot_labels)
            sha = hashlib.sha256(png_bytes).hexdigest()
            dest = images_dir / f"{sha}.png"
            if not dest.exists():
                dest.write_bytes(png_bytes)
            captions_by_sha[sha] = spec.screenshot_caption
            await db.upsert_image(
                ImageRecord(
                    article_id=spec.article_id,
                    page_url=url,
                    image_url=f"https://cdn.example.invalid/fixtures/{spec.screenshot_filename}",
                    sha256=sha,
                    file_path=str(dest),
                    nearest_heading=spec.screenshot_heading or spec.title,
                    paragraph_index=3,
                    alt_text=f"{spec.title} screen",
                    width=640,
                    height=360,
                    status="saved",
                    error=None,
                )
            )

        if spec.decorative_icon:
            small_bytes = _render_small_icon()
            small_sha = hashlib.sha256(small_bytes).hexdigest()
            small_dest = images_dir / f"{small_sha}.png"
            if not small_dest.exists():
                small_dest.write_bytes(small_bytes)
            captions_by_sha[small_sha] = ImageCaptionOutput(
                what_it_shows="Small directional UI arrow icon.",
                ui_elements_and_labels=[],
                visible_text="",
                steps_or_settings_shown=[],
                questions_this_image_answers=[
                    "Decorative icon only?",
                    "Decorative icon only?",
                    "Decorative icon only?",
                ],
                is_decorative=True,
                confidence=0.99,
            )
            await db.upsert_image(
                ImageRecord(
                    article_id=spec.article_id,
                    page_url=url,
                    image_url="https://cdn.example.invalid/fixtures/decorative-arrow.png",
                    sha256=small_sha,
                    file_path=str(small_dest),
                    nearest_heading="Dunning & Failed Payment Grace Window",
                    paragraph_index=2,
                    alt_text="arrow",
                    width=20,
                    height=20,
                    status="saved",
                    error=None,
                )
            )

    await db.finish_run(
        run_id="fixture-crawl-01",
        status="completed",
        fetched_count=len(specs),
        parsed_count=len(specs),
        skipped_count=0,
        failed_count=0,
        images_saved=sum(1 for s in specs if s.screenshot_filename),
        notes="Isolated Prompt 3 fixture crawl pack (14 articles).",
    )
    return db, FixtureVisionClient(captions_by_sha=captions_by_sha)
