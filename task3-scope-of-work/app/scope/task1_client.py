"""Strict HTTP client reaching Task 1 Knowledge Brain exclusively over its versioned REST API."""

from __future__ import annotations

import asyncio
import random
import re
from dataclasses import dataclass, field

import httpx

from app.scope.schemas import KBCitation


@dataclass(slots=True)
class Task1LookupResult:
    """Normalized Knowledge Brain response for a single requirement lookup."""

    available: bool
    answer_status: str
    confidence: float
    answer_markdown: str
    citations: list[KBCitation] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    degraded_notice: str | None = None


def _extract_steps_from_markdown(markdown: str, citations: list[KBCitation]) -> list[str]:
    """Pull numbered or bulleted actionable steps from grounded KB text."""
    steps: list[str] = []
    for raw_line in markdown.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.match(r"^(?:\d+[.)]|[-*])\s+", line):
            cleaned = re.sub(r"^(?:\d+[.)]|[-*])\s+", "", line).strip()
            if cleaned and not cleaned.lower().startswith("source:"):
                steps.append(cleaned)
    if not steps and citations:
        for cite in citations[:2]:
            snippet = " ".join(cite.snippet.split())
            if snippet:
                steps.append(f"[{cite.title}] {snippet[:220]}")
    return steps[:6]


class Task1Client:
    """Async REST client for Task 1 `/v1/*` endpoints with retries and backoff."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        timeout_s: float = 15.0,
        max_attempts: int = 3,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._max_attempts = max(1, max_attempts)
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(timeout_s),
            headers={"X-API-Key": self._api_key},
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _request_with_retry(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, object] | None = None,
    ) -> httpx.Response:
        last_exc: Exception | None = None
        for attempt in range(self._max_attempts):
            try:
                response = await self._client.request(method, path, json=json_body)
                if (
                    response.status_code in {429, 500, 502, 503, 504}
                    and attempt + 1 < self._max_attempts
                ):
                    retry_after = response.headers.get("Retry-After")
                    delay = (
                        float(retry_after)
                        if retry_after and retry_after.replace(".", "", 1).isdigit()
                        else (0.35 * (2**attempt)) + random.uniform(0.05, 0.25)
                    )
                    await asyncio.sleep(min(delay, 5.0))
                    continue
                return response
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt + 1 < self._max_attempts:
                    await asyncio.sleep((0.35 * (2**attempt)) + random.uniform(0.05, 0.25))
                    continue
                raise
        assert last_exc is not None  # pragma: no cover
        raise last_exc

    async def health(self) -> bool:
        """Check whether Task 1 `/v1/health` responds HTTP 200."""
        try:
            resp = await self._request_with_retry("GET", "/v1/health")
            return resp.status_code == 200
        except Exception:
            return False

    async def lookup_requirement(
        self,
        *,
        requirement_title: str,
        client_words: str,
        conversation_id: str | None = None,
    ) -> Task1LookupResult:
        """Query Task 1 `/v1/ask` (falling back to `/v1/search`) over HTTP."""
        question = f"{requirement_title}: {client_words}".strip()
        ask_payload: dict[str, object] = {"question": question}
        if conversation_id:
            ask_payload["conversation_id"] = conversation_id

        try:
            ask_resp = await self._request_with_retry("POST", "/v1/ask", json_body=ask_payload)
        except Exception as exc:
            return Task1LookupResult(
                available=False,
                answer_status="unavailable",
                confidence=0.0,
                answer_markdown="",
                degraded_notice=f"Task 1 Knowledge Brain unavailable: {exc}",
            )

        if ask_resp.status_code == 200:
            data = ask_resp.json()
            raw_citations = data.get("citations") or []
            seen_ask_ids: set[str] = set()
            citations: list[KBCitation] = []
            for item in raw_citations:
                if not isinstance(item, dict):
                    continue
                art_id = str(item.get("article_id", "")).strip()
                if not art_id or art_id in seen_ask_ids:
                    continue
                seen_ask_ids.add(art_id)
                citations.append(
                    KBCitation(
                        article_id=art_id,
                        title=str(item.get("title", "")),
                        url=str(item.get("url", "")),
                        snippet=str(item.get("snippet", "")),
                        image_ids=[str(img) for img in (item.get("image_ids") or [])],
                    )
                )
            answer_md = str(data.get("answer_markdown", ""))
            status = str(data.get("status", "unknown"))
            confidence = float(data.get("confidence", 0.0) or 0.0)
            if citations or status in {"answered", "partial"}:
                return Task1LookupResult(
                    available=True,
                    answer_status=status,
                    confidence=confidence,
                    answer_markdown=answer_md,
                    citations=citations,
                    steps=_extract_steps_from_markdown(answer_md, citations),
                )

        # Fall back to /v1/search when /v1/ask returns non-200 or unknown/empty citations.
        try:
            search_resp = await self._request_with_retry(
                "POST",
                "/v1/search",
                json_body={"query": question, "top_k": 4},
            )
        except Exception as exc:
            return Task1LookupResult(
                available=False,
                answer_status="unavailable",
                confidence=0.0,
                answer_markdown="",
                degraded_notice=f"Task 1 search unavailable: {exc}",
            )

        if search_resp.status_code != 200:
            return Task1LookupResult(
                available=False,
                answer_status="unavailable",
                confidence=0.0,
                answer_markdown="",
                degraded_notice=f"Task 1 returned HTTP {search_resp.status_code}",
            )

        search_data = search_resp.json()
        results = search_data.get("results") or []
        passages = results if isinstance(results, list) else []
        seen_ids: set[str] = set()
        search_citations: list[KBCitation] = []
        top_score = 0.0
        for row in passages:
            if not isinstance(row, dict):
                continue
            art_id = str(row.get("article_id", "")).strip()
            score = float(row.get("score", 0.0) or 0.0)
            top_score = max(top_score, score)
            if not art_id or art_id in seen_ids or score < 0.25:
                continue
            seen_ids.add(art_id)
            search_citations.append(
                KBCitation(
                    article_id=art_id,
                    title=str(row.get("title", "")),
                    url=str(row.get("url", "")),
                    snippet=str(row.get("snippet", "")),
                    image_ids=[str(img) for img in (row.get("image_ids") or [])],
                )
            )
        return Task1LookupResult(
            available=True,
            answer_status="partial" if search_citations else "unknown",
            confidence=min(1.0, top_score),
            answer_markdown="",
            citations=search_citations,
            steps=_extract_steps_from_markdown("", search_citations),
        )
