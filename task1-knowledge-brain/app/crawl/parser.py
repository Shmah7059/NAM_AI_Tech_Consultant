from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup, NavigableString, Tag

from app.crawl.db import PageKind

_ARTICLE_ID_RE = re.compile(r"/articles/(\d+)")
_FOLDER_ID_RE = re.compile(r"/folders/(\d+)")
_CATEGORY_ID_RE = re.compile(r"/solutions/(\d+)$")
_MODIFIED_TEXT_RE = re.compile(
    r"(?:Modified|Updated)\s*(?:on)?\s*:?\s*([A-Za-z0-9,:\-+\s]{4,40})",
    re.IGNORECASE,
)
_BLOCK_TAG_NAMES = (
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "p",
    "ul",
    "ol",
    "table",
    "pre",
    "blockquote",
    "hr",
    "div",
    "section",
    "article",
    "figure",
)


@dataclass(frozen=True)
class ImageCandidate:
    """Content image candidate extracted with document position context."""

    image_url: str
    alt_text: str
    declared_width: int
    declared_height: int
    css_class: str
    nearest_heading: str
    paragraph_index: int


@dataclass
class ParsedPage:
    """Structured output of parsing a help-center HTML page."""

    url: str
    kind: PageKind
    article_id: str
    title: str
    category: str
    folder: str
    breadcrumbs: list[str]
    updated_at: str | None
    markdown: str
    images: list[ImageCandidate] = field(default_factory=list)


def classify_url(url: str) -> PageKind:
    """Classify a sitemap or crawled URL into article, folder, category, or other."""
    path = urlparse(url).path.rstrip("/")
    if "/support/solutions/articles/" in path:
        return "article"
    if "/support/solutions/folders/" in path:
        return "folder"
    if _CATEGORY_ID_RE.search(path):
        return "category"
    return "other"


def extract_article_id(url: str) -> str:
    """Extract numeric ID or deterministic fallback slug from URL."""
    path = urlparse(url).path.rstrip("/")
    for pattern in (_ARTICLE_ID_RE, _FOLDER_ID_RE, _CATEGORY_ID_RE):
        match = pattern.search(path)
        if match:
            return match.group(1)
    slug = path.strip("/").split("/")[-1]
    return slug or "root"


def _parse_dim(raw: object) -> int:
    if raw is None:
        return 0
    text = str(raw).strip().lower().removesuffix("px")
    try:
        val = int(float(text))
        return max(0, val)
    except ValueError:
        return 0


def _clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _extract_breadcrumbs(soup: BeautifulSoup) -> list[str]:
    selectors = [
        "div.breadcrumb a",
        "nav[aria-label='breadcrumb'] a",
        "ol.breadcrumb a",
        "ul.breadcrumb a",
        ".c-breadcrumb a",
    ]
    for sel in selectors:
        links = soup.select(sel)
        if links:
            crumbs = [_clean_whitespace(a.get_text(" ", strip=True)) for a in links]
            return [c for c in crumbs if c]
    return []


def _extract_title(soup: BeautifulSoup, root: Tag | BeautifulSoup) -> str:
    for selector in ("h1.post-title", "h1", "h2.post-title"):
        node = root.select_one(selector) or soup.select_one(selector)
        if node is not None:
            txt = _clean_whitespace(node.get_text(" ", strip=True))
            if txt:
                return txt
    if soup.title and soup.title.string:
        raw_title = _clean_whitespace(soup.title.string)
        return raw_title.split("|")[0].strip()
    return "Untitled"


def _extract_updated_at(
    soup: BeautifulSoup,
    root: Tag | BeautifulSoup,
    sitemap_lastmod: str | None,
) -> str | None:
    meta_mod = soup.select_one("meta[property='article:modified_time'], meta[name='last-modified']")
    if meta_mod is not None and meta_mod.get("content"):
        return str(meta_mod["content"]).strip()

    time_el = root.select_one("time[datetime]") or soup.select_one("time[datetime]")
    if time_el is not None and time_el.get("datetime"):
        return str(time_el["datetime"]).strip()

    for sel in (".article-updated", ".modified-date", ".updated-at"):
        el = root.select_one(sel)
        if el is not None:
            txt = _clean_whitespace(el.get_text(" ", strip=True))
            if txt:
                return txt

    body_txt = root.get_text(" ", strip=True)[:500]
    match = _MODIFIED_TEXT_RE.search(body_txt)
    if match:
        return match.group(1).strip()

    return sitemap_lastmod


def _extract_hierarchy(
    *,
    kind: PageKind,
    breadcrumbs: list[str],
    soup: BeautifulSoup,
    title: str,
) -> tuple[str, str]:
    """Resolve (category, folder) from breadcrumbs with meta/attribute fallbacks."""
    category = ""
    folder = ""

    if kind == "article":
        # BD article breadcrumbs: [Home, Category, Folder, Article]
        if len(breadcrumbs) >= 4:
            category = breadcrumbs[1]
            folder = breadcrumbs[2]
        elif len(breadcrumbs) in (2, 3):
            category = breadcrumbs[1]
    elif kind == "folder":
        if len(breadcrumbs) >= 2:
            category = breadcrumbs[1]
        folder = title
    elif kind == "category":
        category = title

    if not category:
        cat_meta = soup.select_one("meta[name='article:category']")
        if cat_meta is not None and cat_meta.get("content"):
            category = str(cat_meta["content"]).strip()
    if not folder:
        folder_meta = soup.select_one("meta[name='article:folder']")
        if folder_meta is not None and folder_meta.get("content"):
            folder = str(folder_meta["content"]).strip()

    return category, folder


def _strip_noise(container: Tag) -> None:
    noise_selectors = [
        "script",
        "style",
        "noscript",
        "nav",
        "header",
        "footer",
        ".sidebar",
        "#related_articles",
        ".related-article-list",
        ".related-articles",
        ".article-footer-content",
        ".article-vote",
        ".the-article-link",
        ".breadcrumb",
        "[role='navigation']",
    ]
    for sel in noise_selectors:
        for el in container.select(sel):
            el.decompose()


class _MarkdownWalker:
    """Walks cleaned DOM elements to emit Markdown and track image positions."""

    def __init__(self, *, page_url: str, initial_heading: str) -> None:
        self.page_url = page_url
        self.current_heading = initial_heading
        self.paragraph_index = 0
        self.blocks: list[str] = []
        self.images: list[ImageCandidate] = []
        self._seen_title_h1 = False

    def walk_root(self, root: Tag) -> None:
        for child in root.children:
            self._handle_block(child)

    def _handle_block(self, node: object, *, list_indent: int = 0) -> None:
        if isinstance(node, NavigableString):
            txt = _clean_whitespace(str(node))
            if txt:
                self.paragraph_index += 1
                self.blocks.append(txt)
            return
        if not isinstance(node, Tag):
            return

        tag = node.name.lower()

        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            text = _clean_whitespace(self._render_inline(node))
            if not text:
                return
            level = int(tag[1])
            if tag == "h1" and not self._seen_title_h1 and text == self.current_heading:
                # Keep the article title as top heading once, without duplicating body title.
                self._seen_title_h1 = True
                self.blocks.append(f"# {text}")
                return
            self.current_heading = text
            self.paragraph_index += 1
            self.blocks.append(f"{'#' * level} {text}")
            return

        if tag in ("p", "figcaption"):
            if node.find(_BLOCK_TAG_NAMES) is not None:
                self._walk_mixed_children(node, list_indent=list_indent)
                return
            rendered = self._render_inline(node).strip()
            if rendered:
                self.paragraph_index += 1
                self.blocks.append(rendered)
            return

        if tag == "img":
            self._record_image(node)
            src = self._resolve_img_src(node)
            if src:
                alt = _clean_whitespace(str(node.get("alt") or ""))
                self.paragraph_index += 1
                self.blocks.append(f"![{alt}]({src})")
            return

        if tag in ("ul", "ol"):
            rendered_list = self._render_list(node, ordered=(tag == "ol"), indent=list_indent)
            if rendered_list:
                self.paragraph_index += 1
                self.blocks.append(rendered_list)
            return

        if tag == "table":
            rendered_table = self._render_table(node)
            if rendered_table:
                self.paragraph_index += 1
                self.blocks.append(rendered_table)
            return

        if tag == "pre":
            code_text = node.get_text("\n", strip=False).strip("\n")
            if code_text:
                self.paragraph_index += 1
                self.blocks.append(f"```\n{code_text}\n```")
            return

        if tag == "blockquote":
            quote_text = _clean_whitespace(self._render_inline(node))
            if quote_text:
                self.paragraph_index += 1
                lines = [f"> {line}" for line in quote_text.splitlines() if line.strip()]
                self.blocks.append("\n".join(lines))
            return

        if tag == "hr":
            self.blocks.append("---")
            return

        # Recover gracefully when unclosed tags (e.g. <b> or <div>) wrap block elements.
        if node.find(_BLOCK_TAG_NAMES) is not None:
            self._walk_mixed_children(node, list_indent=list_indent)
        else:
            rendered = self._render_inline(node).strip()
            if rendered:
                self.paragraph_index += 1
                self.blocks.append(rendered)

    def _walk_mixed_children(self, container: Tag, *, list_indent: int) -> None:
        inline_buf: list[str] = []

        def flush_inline() -> None:
            txt = re.sub(r"[ \t]+", " ", "".join(inline_buf)).strip()
            inline_buf.clear()
            if txt:
                self.paragraph_index += 1
                self.blocks.append(txt)

        for child in container.children:
            if isinstance(child, Tag) and (
                child.name.lower() in _BLOCK_TAG_NAMES or child.find(_BLOCK_TAG_NAMES) is not None
            ):
                flush_inline()
                self._handle_block(child, list_indent=list_indent)
            else:
                inline_buf.append(self._render_inline(child))
        flush_inline()

    def _render_list(self, list_tag: Tag, *, ordered: bool, indent: int) -> str:
        lines: list[str] = []
        counter = 1
        for child in list_tag.children:
            if not isinstance(child, Tag):
                continue
            if child.name.lower() == "li":
                counter = self._emit_li(
                    child, ordered=ordered, indent=indent, lines=lines, counter=counter
                )
            elif child.name.lower() in ("ul", "ol"):
                nested = self._render_list(
                    child,
                    ordered=(child.name.lower() == "ol"),
                    indent=indent + 1,
                )
                if nested:
                    lines.append(nested)
            elif child.name.lower() == "table":
                tbl = self._render_table(child)
                if tbl:
                    lines.append(tbl)
        return "\n".join(lines)

    def _emit_li(
        self,
        li_tag: Tag,
        *,
        ordered: bool,
        indent: int,
        lines: list[str],
        counter: int,
    ) -> int:
        prefix_pad = "  " * indent
        inline_parts: list[str] = []
        nested_blocks: list[str] = []
        sibling_lis: list[Tag] = []

        for item_child in li_tag.children:
            if isinstance(item_child, Tag) and item_child.name.lower() == "li":
                # html.parser nests unclosed sibling <li> elements inside the preceding <li>.
                sibling_lis.append(item_child)
            elif isinstance(item_child, Tag) and item_child.name.lower() in ("ul", "ol"):
                nested = self._render_list(
                    item_child,
                    ordered=(item_child.name.lower() == "ol"),
                    indent=indent + 1,
                )
                if nested:
                    nested_blocks.append(nested)
            elif isinstance(item_child, Tag) and item_child.name.lower() == "table":
                tbl = self._render_table(item_child)
                if tbl:
                    nested_blocks.append(tbl)
            else:
                inline_parts.append(self._render_inline(item_child))

        text = re.sub(r"\s+", " ", "".join(inline_parts)).strip()
        bullet = f"{counter}." if ordered else "-"
        if text or nested_blocks:
            lines.append(f"{prefix_pad}{bullet} {text}".rstrip())
            lines.extend(nested_blocks)
            counter += 1

        for sib in sibling_lis:
            counter = self._emit_li(
                sib,
                ordered=ordered,
                indent=indent,
                lines=lines,
                counter=counter,
            )
        return counter

    def _collect_cell(self, cell: Tag, out: list[str]) -> None:
        parts: list[str] = []
        nested_cells: list[Tag] = []
        for child in cell.children:
            if isinstance(child, Tag) and child.name.lower() in ("th", "td", "tr"):
                if child.name.lower() in ("th", "td"):
                    nested_cells.append(child)
                # Nested <tr> is handled separately by table.find_all("tr").
            else:
                parts.append(self._render_inline(child))
        out.append(_clean_whitespace("".join(parts)).replace("|", "\\|"))
        for nc in nested_cells:
            self._collect_cell(nc, out)

    def _render_table(self, table: Tag) -> str:
        rows: list[list[str]] = []
        for tr in table.find_all("tr"):
            row_vals: list[str] = []
            for child in tr.children:
                if isinstance(child, Tag) and child.name.lower() in ("th", "td"):
                    self._collect_cell(child, row_vals)
            if not row_vals:
                for cell in tr.find_all(["th", "td"]):
                    self._collect_cell(cell, row_vals)
            if row_vals:
                rows.append(row_vals)

        if not rows:
            return ""
        col_count = max(len(r) for r in rows)
        if col_count == 0:
            return ""

        padded = [r + [""] * (col_count - len(r)) for r in rows]
        header = padded[0]
        sep = ["---"] * col_count
        lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(sep) + " |",
        ]
        for data_row in padded[1:]:
            lines.append("| " + " | ".join(data_row) + " |")
        return "\n".join(lines)

    def _render_inline(self, node: object) -> str:
        if isinstance(node, NavigableString):
            return str(node)
        if not isinstance(node, Tag):
            return ""

        tag = node.name.lower()
        if tag == "br":
            return "\n"
        if tag == "img":
            self._record_image(node)
            src = self._resolve_img_src(node)
            if not src:
                return ""
            alt = _clean_whitespace(str(node.get("alt") or ""))
            return f"![{alt}]({src})"

        inner = "".join(self._render_inline(c) for c in node.children)
        cleaned = re.sub(r"[ \t]+", " ", inner)

        if tag in ("strong", "b"):
            txt = cleaned.strip()
            return f"**{txt}**" if txt else ""
        if tag in ("em", "i"):
            txt = cleaned.strip()
            return f"*{txt}*" if txt else ""
        if tag == "code":
            txt = cleaned.strip()
            return f"`{txt}`" if txt else ""
        if tag == "a":
            href = str(node.get("href") or "").strip()
            txt = cleaned.strip() or href
            if not href or href.startswith("#") or href.lower().startswith("javascript:"):
                return txt
            resolved = urljoin(self.page_url, href)
            return f"[{txt}]({resolved})"
        return cleaned

    def _resolve_img_src(self, img: Tag) -> str:
        raw_val = img.get("src") or img.get("data-src") or img.get("data-original") or ""
        raw_src = str(raw_val).strip()
        if not raw_src:
            return ""
        if raw_src.startswith("data:"):
            return raw_src
        return urljoin(self.page_url, raw_src)

    def _record_image(self, img: Tag) -> None:
        src = self._resolve_img_src(img)
        if not src:
            return
        raw_class = img.get("class")
        css_class = " ".join(raw_class) if isinstance(raw_class, list) else str(raw_class or "")
        self.images.append(
            ImageCandidate(
                image_url=src,
                alt_text=_clean_whitespace(str(img.get("alt") or "")),
                declared_width=_parse_dim(img.get("width")),
                declared_height=_parse_dim(img.get("height")),
                css_class=css_class,
                nearest_heading=self.current_heading,
                paragraph_index=self.paragraph_index,
            )
        )


def parse_html_page(
    *,
    url: str,
    html: str,
    kind: PageKind | None = None,
    sitemap_lastmod: str | None = None,
) -> ParsedPage:
    """Parse crawled HTML into structured metadata, clean Markdown, and image candidates."""
    resolved_kind = kind or classify_url(url)
    article_id = extract_article_id(url)
    soup = BeautifulSoup(html, "html.parser")

    breadcrumbs = _extract_breadcrumbs(soup)
    # Locate the main article/content node before stripping site-wide chrome.
    main_container: Tag | None = None
    for selector in (
        "article#article-body",
        "article.article-body",
        "#article-body",
        "section.main",
        "main",
        "article",
        "body",
    ):
        found = soup.select_one(selector)
        if found is not None:
            main_container = found
            break

    root_for_meta: Tag | BeautifulSoup = main_container if main_container is not None else soup
    title = _extract_title(soup, root_for_meta)
    category, folder = _extract_hierarchy(
        kind=resolved_kind,
        breadcrumbs=breadcrumbs,
        soup=soup,
        title=title,
    )
    updated_at = _extract_updated_at(soup, root_for_meta, sitemap_lastmod)

    # Clone/copy container via re-parse of main_container or strip in place safely.
    if main_container is None:
        wrapper = BeautifulSoup(html, "html.parser")
        body_root = wrapper.new_tag("div")
        for el in list(wrapper.contents):
            if isinstance(el, Tag):
                body_root.append(el)
    else:
        body_root = main_container

    _strip_noise(body_root)

    walker = _MarkdownWalker(page_url=url, initial_heading=title)
    walker.walk_root(body_root)

    markdown = "\n\n".join(b for b in walker.blocks if b.strip()).strip()
    if not markdown.startswith("# ") and title:
        markdown = f"# {title}\n\n{markdown}".strip()

    return ParsedPage(
        url=url,
        kind=resolved_kind,
        article_id=article_id,
        title=title,
        category=category,
        folder=folder,
        breadcrumbs=breadcrumbs,
        updated_at=updated_at,
        markdown=markdown,
        images=walker.images,
    )
