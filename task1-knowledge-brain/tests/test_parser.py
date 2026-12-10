from __future__ import annotations

from pathlib import Path

from app.crawl.parser import parse_html_page

FIXTURES = Path(__file__).parent / "fixtures" / "html"


def test_parse_bd_article_steps_and_drop_chrome() -> None:
    html = (FIXTURES / "01_bd_article_steps.html").read_text(encoding="utf-8")
    parsed = parse_html_page(
        url="https://support.brilliantdirectories.com/support/solutions/articles/5000558363-emails-email-accounts",
        html=html,
        sitemap_lastmod="2026-10-13T14:46:38-07:00",
    )
    assert parsed.kind == "article"
    assert parsed.article_id == "5000558363"
    assert parsed.title == "Emails » Email Accounts"
    assert parsed.category == "Section: Emails"
    assert parsed.folder == "Email Accounts"
    assert parsed.updated_at == "2026-10-13T14:46:38-07:00"
    assert "1. Open **Emails** in the left sidebar." in parsed.markdown
    assert "2. Click *Email Accounts* and select `Connect Live Domain`." in parsed.markdown
    # Header logos, countdown banners, footer, sidebar, and related links must be stripped.
    assert "countdownmail" not in parsed.markdown
    assert "brilliant-directories-logo" not in parsed.markdown
    assert "Was this helpful" not in parsed.markdown
    assert "Sidebar Links" not in parsed.markdown
    assert "Email Forwarders" not in parsed.markdown
    assert len(parsed.images) == 1
    assert parsed.images[0].nearest_heading == "Creating a Mailbox"


def test_parse_table_heavy_article() -> None:
    html = (FIXTURES / "02_table_heavy.html").read_text(encoding="utf-8")
    parsed = parse_html_page(
        url="https://support.brilliantdirectories.com/support/solutions/articles/12000010001-plan-limits",
        html=html,
    )
    assert parsed.category == "Section: Finance"
    assert parsed.folder == "Membership Plans"
    assert "| Plan Tier | Max Categories | Search Behavior \\| Notes |" in parsed.markdown
    assert "| Basic | 3 | Standard \\| Keyword |" in parsed.markdown
    assert "| Pro | 25 | Exact Match Enabled |" in parsed.markdown
    assert "- Configure defaults under **Finance > Membership Plans**." in parsed.markdown


def test_parse_image_heavy_tracks_positions_and_data_src() -> None:
    html = (FIXTURES / "03_image_heavy.html").read_text(encoding="utf-8")
    parsed = parse_html_page(
        url="https://support.brilliantdirectories.com/support/solutions/articles/12000020002-search-visual-guide",
        html=html,
    )
    assert len(parsed.images) == 5
    step1 = [im for im in parsed.images if "step1-general.png" in im.image_url][0]
    step2 = [im for im in parsed.images if "step2-toggle.png" in im.image_url][0]
    assert step1.nearest_heading == "Step 1: Open General Settings"
    assert step2.nearest_heading == "Step 2: Toggle Strict Keyword Matching"
    assert step2.paragraph_index > step1.paragraph_index
    assert step2.image_url.startswith("https://support.brilliantdirectories.com/images/")


def test_parse_malformed_html_recovers_cleanly() -> None:
    html = (FIXTURES / "04_malformed.html").read_text(encoding="utf-8")
    parsed = parse_html_page(
        url="https://support.brilliantdirectories.com/support/solutions/articles/12000030003-broken-markup",
        html=html,
    )
    assert parsed.title == "Broken Markup Recovery Guide"
    assert parsed.category == "Section: Troubleshooting"
    assert parsed.folder == "HTML Errors"
    assert "- First broken bullet" in parsed.markdown
    assert "1. Sub-step one" in parsed.markdown
    assert "| Setting | Value |" in parsed.markdown
    assert "Related noise" not in parsed.markdown


def test_parse_category_folder_and_code_quotes_fixtures() -> None:
    cat_html = (FIXTURES / "05_category_page.html").read_text(encoding="utf-8")
    cat = parse_html_page(
        url="https://support.brilliantdirectories.com/support/solutions/12000001517",
        html=cat_html,
    )
    assert cat.kind == "category"
    assert cat.category == "Section: Emails"

    folder_html = (FIXTURES / "06_folder_page.html").read_text(encoding="utf-8")
    folder = parse_html_page(
        url="https://support.brilliantdirectories.com/support/solutions/folders/5000264973",
        html=folder_html,
    )
    assert folder.kind == "folder"
    assert folder.category == "Get Started Here"
    assert folder.folder == "Using The Support Center"

    code_html = (FIXTURES / "07_code_and_quotes.html").read_text(encoding="utf-8")
    code = parse_html_page(
        url="https://support.brilliantdirectories.com/support/solutions/articles/12000040004-custom-css",
        html=code_html,
    )
    assert code.updated_at == "2026-11-15T09:30:00Z"
    assert "> Always back up custom widgets" in code.markdown
    assert "```\n.member-card { border-radius: 8px; }\n```" in code.markdown
