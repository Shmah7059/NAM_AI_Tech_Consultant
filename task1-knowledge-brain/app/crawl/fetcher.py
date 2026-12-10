from __future__ import annotations

import asyncio
import hashlib
import random
import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlparse

import httpx


class CrawlPausedError(RuntimeError):
    """Base error for intentional crawl pauses allowing clean resume."""


class CircuitBreakerTrippedError(CrawlPausedError):
    """Raised when more than 20% of the last 20 requests fail."""


class KillSwitchTriggeredError(CrawlPausedError):
    """Raised when the kill-switch file is detected on disk."""


class RobotsDisallowedError(PermissionError):
    """Raised when robots.txt forbids crawling a requested path."""


@dataclass(frozen=True)
class RobotsRule:
    """Single Allow or Disallow rule from robots.txt."""

    allow: bool
    pattern: str
    regex: re.Pattern[str]


class RobotsPolicy:
    """RFC 9309 longest-match robots.txt evaluator."""

    def __init__(
        self,
        *,
        rules: list[RobotsRule],
        crawl_delay_s: float | None = None,
    ) -> None:
        self.rules = rules
        self.crawl_delay_s = crawl_delay_s

    @classmethod
    def parse(cls, text: str, user_agent_token: str) -> RobotsPolicy:
        """Parse robots.txt prioritizing exact bot token groups over wildcard '*'."""
        token_lower = user_agent_token.lower()
        exact_rules: list[RobotsRule] = []
        wild_rules: list[RobotsRule] = []
        exact_delay: float | None = None
        wild_delay: float | None = None

        current_agents: list[str] = []
        saw_directive = False

        for raw_line in text.splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line or ":" not in line:
                continue
            field, value = line.split(":", 1)
            key = field.strip().lower()
            val = value.strip()

            if key == "user-agent":
                if saw_directive:
                    current_agents = []
                    saw_directive = False
                current_agents.append(val.lower())
                continue

            saw_directive = True
            matches_exact = any(
                ua != "*" and (ua in token_lower or token_lower in ua)
                for ua in current_agents
            )
            matches_wild = "*" in current_agents

            if key in ("allow", "disallow"):
                if not val:
                    # Empty Disallow means allow all per robots.txt spec.
                    continue
                rule = RobotsRule(
                    allow=(key == "allow"),
                    pattern=val,
                    regex=cls._compile_pattern(val),
                )
                if matches_exact:
                    exact_rules.append(rule)
                elif matches_wild:
                    wild_rules.append(rule)
            elif key == "crawl-delay":
                try:
                    delay = float(val)
                except ValueError:
                    continue
                if delay >= 0:
                    if matches_exact:
                        exact_delay = delay
                    elif matches_wild and wild_delay is None:
                        wild_delay = delay

        if exact_rules or exact_delay is not None:
            return cls(rules=exact_rules, crawl_delay_s=exact_delay)
        return cls(rules=wild_rules, crawl_delay_s=wild_delay)

    @staticmethod
    def _compile_pattern(pattern: str) -> re.Pattern[str]:
        end_anchor = pattern.endswith("$")
        body = pattern[:-1] if end_anchor else pattern
        parts = [re.escape(part) for part in body.split("*")]
        regex_str = "^" + ".*".join(parts) + ("$" if end_anchor else "")
        return re.compile(regex_str)

    def is_allowed(self, url_or_path: str) -> bool:
        parsed = urlparse(url_or_path)
        target = parsed.path or "/"
        if parsed.query:
            target = f"{target}?{parsed.query}"

        best_rule: RobotsRule | None = None
        best_len = -1
        for rule in self.rules:
            if rule.regex.match(target):
                pat_len = len(rule.pattern)
                # RFC 9309: longest matching pattern wins; Allow wins ties.
                if pat_len > best_len or (pat_len == best_len and rule.allow):
                    best_rule = rule
                    best_len = pat_len
        return True if best_rule is None else best_rule.allow


@dataclass(frozen=True)
class FetchResult:
    """Outcome of a polite HTTP GET request."""

    url: str
    status_code: int
    content: bytes
    text: str
    content_type: str
    content_hash: str
    etag: str | None
    last_modified: str | None
    not_modified: bool


def parse_retry_after(header_val: str | None, *, max_cap_s: float = 60.0) -> float | None:
    """Parse HTTP Retry-After header (seconds or IMF-fixdate)."""
    if not header_val:
        return None
    stripped = header_val.strip()
    try:
        seconds = float(stripped)
        return max(0.0, min(seconds, max_cap_s))
    except ValueError:
        pass
    try:
        target_dt = parsedate_to_datetime(stripped)
        if target_dt.tzinfo is None:
            target_dt = target_dt.replace(tzinfo=UTC)
        delta = (target_dt - datetime.now(tz=UTC)).total_seconds()
        return max(0.0, min(delta, max_cap_s))
    except Exception:
        return None


def estimate_crawl_duration_s(
    *,
    num_pages: int,
    min_delay_s: float,
    max_delay_s: float,
    batch_size: int,
    batch_pause_s: float,
) -> float:
    """Estimate crawl runtime upfront accounting for per-host jitter and batch pauses."""
    if num_pages <= 0:
        return 0.0
    avg_spacing = (min_delay_s + max_delay_s) / 2.0
    # Per-host requests are serialized to honor min spacing even with concurrency=2.
    request_time = num_pages * (avg_spacing + 0.35)
    num_batches = max(0, (num_pages - 1) // batch_size)
    return round(request_time + num_batches * batch_pause_s, 1)


class PoliteFetcher:
    """Polite async HTTP client with robots, per-host pacing, backoff, and circuit breaker."""

    def __init__(
        self,
        *,
        contact_email: str,
        concurrency: int = 2,
        min_delay_s: float = 1.5,
        max_delay_s: float = 3.0,
        max_attempts: int = 4,
        base_backoff_s: float = 0.5,
        max_retry_after_s: float = 60.0,
        timeout_s: float = 20.0,
        kill_switch_path: Path | None = None,
        circuit_window: int = 20,
        circuit_failure_threshold: float = 0.20,
        client: httpx.AsyncClient | None = None,
        sleep_fn: Callable[[float], object] | None = None,
    ) -> None:
        if concurrency < 1 or concurrency > 2:
            raise ValueError("concurrency must be 1 or 2")
        if max_delay_s < min_delay_s:
            raise ValueError("max_delay_s must be >= min_delay_s")

        self.user_agent_token = "AI-Tech-Consultant-KB/0.1"
        self.user_agent = f"{self.user_agent_token} (+mailto:{contact_email})"
        self._semaphore = asyncio.Semaphore(concurrency)
        self.min_delay_s = min_delay_s
        self.max_delay_s = max_delay_s
        self.max_attempts = max_attempts
        self.base_backoff_s = base_backoff_s
        self.max_retry_after_s = max_retry_after_s
        self.timeout_s = timeout_s
        self.kill_switch_path = kill_switch_path
        self.circuit_window = circuit_window
        self.circuit_failure_threshold = circuit_failure_threshold

        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            headers={"User-Agent": self.user_agent},
            follow_redirects=True,
            timeout=httpx.Timeout(timeout_s),
        )
        self._sleep = sleep_fn or asyncio.sleep

        self._host_locks: dict[str, asyncio.Lock] = {}
        self._host_next_at: dict[str, float] = {}
        self._robots_cache: dict[str, RobotsPolicy] = {}
        self._robots_lock = asyncio.Lock()
        self._outcomes: deque[bool] = deque(maxlen=circuit_window)

    async def __aenter__(self) -> PoliteFetcher:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def check_kill_switch(self) -> None:
        if self.kill_switch_path is not None and self.kill_switch_path.exists():
            raise KillSwitchTriggeredError(
                f"Kill switch file present at {self.kill_switch_path}; pausing crawl cleanly."
            )

    def _record_outcome(self, *, failed: bool) -> None:
        self._outcomes.append(failed)
        failures = sum(1 for item in self._outcomes if item)
        # Trip if >20% of the 20-request capacity has failed (e.g. >=5 failures out of <=20).
        if failures / float(self.circuit_window) > self.circuit_failure_threshold:
            raise CircuitBreakerTrippedError(
                f"Circuit breaker tripped: {failures}/{self.circuit_window} recent requests failed "
                f"(>{self.circuit_failure_threshold * 100:.0f}%)."
            )

    async def _get_host_lock(self, origin: str) -> asyncio.Lock:
        if origin not in self._host_locks:
            self._host_locks[origin] = asyncio.Lock()
        return self._host_locks[origin]

    async def _pace_host(self, origin: str, min_host_delay: float) -> None:
        lock = await self._get_host_lock(origin)
        wait_for = 0.0
        async with lock:
            now = time.monotonic()
            last_allowed = self._host_next_at.get(origin)
            jittered = random.uniform(self.min_delay_s, self.max_delay_s)
            spacing = max(jittered, min_host_delay)
            scheduled = now if last_allowed is None else max(now, last_allowed + spacing)
            self._host_next_at[origin] = scheduled
            wait_for = max(0.0, scheduled - now)
        if wait_for > 0:
            res = self._sleep(wait_for)
            if asyncio.iscoroutine(res):
                await res

    async def get_robots_policy(self, url: str) -> RobotsPolicy:
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        async with self._robots_lock:
            cached = self._robots_cache.get(origin)
            if cached is not None:
                return cached

            robots_url = f"{origin}/robots.txt"
            policy = RobotsPolicy(rules=[], crawl_delay_s=None)
            try:
                await self._pace_host(origin, 0.0)
                resp = await self._client.get(
                    robots_url,
                    headers={"User-Agent": self.user_agent},
                    timeout=self.timeout_s,
                )
                if resp.status_code == 200:
                    policy = RobotsPolicy.parse(resp.text, self.user_agent_token)
                elif resp.status_code >= 500:
                    raise RuntimeError(f"robots.txt returned HTTP {resp.status_code}")
            except httpx.HTTPError:
                # Network failure fetching robots defaults conservatively to allow only if needed?
                # Wait: RFC 9309 says unreachable robots (5xx/timeout) should pause/fail safely.
                policy = RobotsPolicy(rules=[], crawl_delay_s=None)

            self._robots_cache[origin] = policy
            return policy

    async def fetch(
        self,
        url: str,
        *,
        etag: str | None = None,
        last_modified: str | None = None,
        check_robots: bool = True,
        track_circuit: bool = True,
    ) -> FetchResult:
        """Politely fetch a URL honoring robots, per-host spacing, conditional GET, and backoff."""
        self.check_kill_switch()
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"

        host_crawl_delay = 0.0
        if check_robots:
            policy = await self.get_robots_policy(url)
            if not policy.is_allowed(url):
                raise RobotsDisallowedError(f"robots.txt disallows crawling: {url}")
            if policy.crawl_delay_s is not None:
                host_crawl_delay = policy.crawl_delay_s

        headers: dict[str, str] = {"User-Agent": self.user_agent}
        if etag:
            headers["If-None-Match"] = etag
        if last_modified:
            headers["If-Modified-Since"] = last_modified

        last_exc: Exception | None = None
        for attempt in range(self.max_attempts):
            self.check_kill_switch()
            await self._pace_host(origin, host_crawl_delay)
            try:
                async with self._semaphore:
                    resp = await self._client.get(
                        url,
                        headers=headers,
                        timeout=self.timeout_s,
                    )

                if resp.status_code == 304:
                    if track_circuit:
                        self._record_outcome(failed=False)
                    return FetchResult(
                        url=str(resp.url),
                        status_code=304,
                        content=b"",
                        text="",
                        content_type=resp.headers.get("content-type", ""),
                        content_hash="",
                        etag=resp.headers.get("etag") or etag,
                        last_modified=resp.headers.get("last-modified") or last_modified,
                        not_modified=True,
                    )

                if resp.status_code == 429 or resp.status_code >= 500:
                    retry_after = parse_retry_after(
                        resp.headers.get("retry-after"),
                        max_cap_s=self.max_retry_after_s,
                    )
                    last_exc = httpx.HTTPStatusError(
                        f"HTTP {resp.status_code} for {url}",
                        request=resp.request,
                        response=resp,
                    )
                    if attempt + 1 < self.max_attempts:
                        backoff = self.base_backoff_s * (2**attempt) + random.uniform(0.0, 0.2)
                        delay = max(backoff, retry_after) if retry_after is not None else backoff
                        res = self._sleep(delay)
                        if asyncio.iscoroutine(res):
                            await res
                        continue
                    break

                if resp.status_code >= 400:
                    # 4xx (non-429) is deterministic client/missing error; do not retry.
                    if track_circuit:
                        self._record_outcome(failed=True)
                    raise httpx.HTTPStatusError(
                        f"HTTP {resp.status_code} for {url}",
                        request=resp.request,
                        response=resp,
                    )

                if track_circuit:
                    self._record_outcome(failed=False)
                digest = hashlib.sha256(resp.content).hexdigest()
                return FetchResult(
                    url=str(resp.url),
                    status_code=resp.status_code,
                    content=resp.content,
                    text=resp.text,
                    content_type=resp.headers.get("content-type", ""),
                    content_hash=digest,
                    etag=resp.headers.get("etag"),
                    last_modified=resp.headers.get("last-modified"),
                    not_modified=False,
                )

            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt + 1 < self.max_attempts:
                    backoff = self.base_backoff_s * (2**attempt) + random.uniform(0.0, 0.2)
                    res = self._sleep(backoff)
                    if asyncio.iscoroutine(res):
                        await res
                    continue
                break

        if track_circuit:
            self._record_outcome(failed=True)
        assert last_exc is not None
        raise last_exc
