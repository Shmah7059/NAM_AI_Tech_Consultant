# Crawl Discovery Findings — `support.brilliantdirectories.com`

Retrieved: `2026-12-10`

## 1. `robots.txt` Check

- URL: `https://support.brilliantdirectories.com/robots.txt` (`HTTP 200`)
- Rules for `User-agent: *` (applies to our crawler `User-Agent`):
  - `Disallow: /support/search`
  - `Disallow: /support/tickets/`
  - `Disallow: /support/login`
  - `Disallow: /support/login-verification`
  - `Disallow: /login/normal/`
  - `Allow: /helpdesk/attachments`
  - `Disallow: /helpdesk/`
  - `Disallow: /public/tickets/`
  - `Disallow: /*/hit$`
  - `Sitemap: https://support.brilliantdirectories.com/support/sitemap.xml`
- `Crawl-delay`: Not specified in `robots.txt` (crawler enforces our `1.5–3.0s` jittered delay per host).
- **Verdict**: Allowed for all target paths (`/support/sitemap.xml`, `/support/solutions/*`, `/helpdesk/attachments/*`). Notice `Allow: /helpdesk/attachments` precedes `Disallow: /helpdesk/`, requiring RFC 9309 longest-match precedence in the robots checker.

## 2. Sitemap Inspection (`https://support.brilliantdirectories.com/support/sitemap.xml`)

- HTTP Status: `200`, `Content-Type: application/xml; charset=utf-8`, Size: `425,742` bytes.
- Root element: `<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">` (`0` child `<sitemap>` entries).
- Total `<url>` count: **`1,719`**.
- `<lastmod>` presence: **Present on all `1,719` / `1,719` URLs** (ISO-8601 timestamps with timezone offset, e.g., `2026-06-09T04:43:28-07:00`, `2026-12-06T08:01:04+00:00`).
- URL patterns:
  - Articles (`1,560`): `/support/solutions/articles/<id>-<slug>`
  - Folders (`145`): `/support/solutions/folders/<id>`
  - Categories (`12`): `/support/solutions/<id>` *(Note: numeric ID directly under `/support/solutions/`, NOT `/categories/`)*
  - Index/home (`2`): `/support/home`, `/support/solutions`

## 3. Hierarchy & Page Structure (`3` Sample Pages Per Level)

Inspected politely (`1.6s` spacing) across 3 Categories (`12000001358`, `12000001516`, `12000001517`), 3 Folders (`5000264973`, `12000000697`, `12000002289`), and 3 Articles (`5000558357`, `5000558363`, `5000558373`).

- **URLs**: Flat numeric IDs; URLs do **not** encode parent category or folder.
- **JSON-LD**: **`0`** `<script type="application/ld+json">` tags found on any of the 9 inspected pages.
- **Breadcrumbs (`<div class="breadcrumb">`)**: Primary authoritative source for `category > folder > article`:
  - **Category pages**: `[("Solution Center Home", "/support/solutions")]`; category heading in `<h2 class="post-title heading">`.
  - **Folder pages**: `[("Solution home", "/support/solutions"), ("<Category>", "/support/solutions/<cat_id>")]`; folder heading in `<h2 class="post-title heading">`.
  - **Article pages**:
    1. `Solution home` (`/support/solutions`)
    2. `<Category Name>` (`/support/solutions/<cat_id>`)
    3. `<Folder Name>` (`/support/solutions/folders/<folder_id>`)
    4. `<Article Title>` (`https://.../support/solutions/articles/<id>-<slug>`)
- **Article content & boilerplate selectors**:
  - Title: `<h1 class="post-title heading">`
  - Main article body: `<article class="article-body" id="article-body">` (inside `<section class="main content ..." id="article-show-<id>">`).
  - Boilerplate/noise to drop: `<header>`, `<nav>`, `.banner-nav`, `.mobile-icon-nav-menu`, `.sidebar`, `#related_articles` / `.related-article-list`, `.article-footer-content`, `.article-vote` (`#article_thumbs_up`, `#article_thumbs_down`), `.footer`, and `<p class="the-article-link">` permalink banner inside `article-body`.
- **Images**:
  - Header/chrome pages embed promotional/logo images (`countdownmail.com/3t6qc3.gif`, `Cyber-Monday-2019-Horizontal-Banner.jpg`, `brilliant-directories-logo.svg`, `marketplacebannertest6.jpg`). Restricting image extraction to `#article-body` eliminates header noise.
  - Real content screenshots inside articles (e.g., `5000558363-emails-email-accounts`) are hosted on Freshdesk S3 CDN (`https://s3.amazonaws.com/cdn.freshdesk.com/data/helpdesk/attachments/production/...`) with classes `fr-fic fr-fil fr-dib` and descriptive `alt` text.
- **Caching headers & updated date**:
  - None of the 9 live pages returned `ETag` or `Last-Modified` HTTP headers, and no visible "Modified on" date appeared in article HTML.
  - Parser/sync design implication: Send `If-None-Match` / `If-Modified-Since` whenever present, and rely on `sitemap.xml` `<lastmod>` + SHA-256 `content_hash` for change detection; extract HTML `<time>`/meta updated dates when present in other portals/fixtures, falling back to sitemap `<lastmod>`.
