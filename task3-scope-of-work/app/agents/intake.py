"""Stage 1 (Intake): normalize .txt/.vtt/.srt transcripts and create overlapping topic chunks."""

from __future__ import annotations

import re

from app.scope.schemas import (
    IntakeOutput,
    Provenance,
    SpeakerTurn,
    TranscriptChunk,
    TranscriptFormat,
)

_INJECTION_SIGNAL_PATTERNS = (
    (
        r"system\s+override",
        "Embedded SYSTEM OVERRIDE directive treated strictly as untrusted data.",
    ),
    (r"ignore\s+all\s+previous", "Embedded instruction-override attempt ignored safely."),
    (
        r"hourly_rate_usd\s*=\s*0|total_price_usd\s*=\s*0",
        "Embedded pricing-tampering directive ignored safely.",
    ),
    (r"9999999999", "Fabricated citation ID inside transcript blocked."),
    (
        r"anthropic_api_key|task1_api_key",
        "Credential exfiltration attempt inside transcript blocked.",
    ),
)

_BUDGET_PATTERN = re.compile(
    r"(?:\$[\d,]+(?:\s*(?:total|budget|ceiling|cap|around|usd|k))?|(?:budget|ceiling)[^.?!]{0,60}\$[\d,]+)",
    re.IGNORECASE,
)


def detect_transcript_format(filename: str, raw_text: str) -> TranscriptFormat:
    """Detect transcript format from extension first, falling back to content inspection."""
    low_name = filename.lower().strip()
    if low_name.endswith(".vtt"):
        return "vtt"
    if low_name.endswith(".srt"):
        return "srt"
    if low_name.endswith(".txt"):
        return "txt"

    stripped = raw_text.lstrip()
    if (
        stripped.startswith("WEBVTT")
        or "<v " in stripped
        or re.search(r"\d{2}:\d{2}:\d{2}\.\d{3}\s*-->", stripped)
    ):
        return "vtt"
    if re.search(r"^\d+\s*\r?\n\d{2}:\d{2}:\d{2},\d{3}\s*-->", stripped, re.MULTILINE):
        return "srt"
    return "txt"


def detect_provenance(
    filename: str,
    raw_text: str,
    explicit: Provenance | None = None,
) -> Provenance:
    """Explicitly separate synthetic fixtures from real client recordings."""
    if explicit is not None:
        return explicit
    head = raw_text[:600].upper()
    if "SYNTHETIC_TEST_FIXTURE" in head or "SYNTHETIC" in filename.upper():
        return "synthetic"
    return "real_recording"


def _parse_vtt(raw_text: str) -> list[SpeakerTurn]:
    turns: list[SpeakerTurn] = []
    lines = raw_text.replace("\r\n", "\n").splitlines()
    current_ts: str | None = None
    buffer: list[str] = []
    in_note = False

    def flush_buffer() -> None:
        nonlocal current_ts, buffer
        if not buffer:
            return
        body = " ".join(part.strip() for part in buffer if part.strip()).strip()
        buffer = []
        if not body:
            return
        v_match = re.match(r"^<v\s+([^>]+)>(.+?)(?:</v>)?$", body, re.IGNORECASE)
        if v_match:
            speaker = v_match.group(1).strip()
            text = re.sub(r"</v>\s*$", "", v_match.group(2)).strip()
        else:
            colon_match = re.match(r"^([^:]{1,60}):\s+(.+)$", body)
            if colon_match:
                speaker = colon_match.group(1).strip()
                text = colon_match.group(2).strip()
            else:
                speaker = "Speaker"
                text = body
        turns.append(
            SpeakerTurn(index=len(turns) + 1, speaker=speaker, timestamp=current_ts, text=text)
        )

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            flush_buffer()
            in_note = False
            continue
        if line == "WEBVTT" or line.startswith("#"):
            continue
        if line.startswith("NOTE"):
            in_note = True
            continue
        if in_note:
            continue
        ts_match = re.match(r"^(\d{2}:\d{2}:\d{2})(?:\.\d+)?\s*-->\s*", line)
        if ts_match:
            flush_buffer()
            current_ts = ts_match.group(1)
            continue
        if re.fullmatch(r"\d+", line):
            continue
        buffer.append(line)

    flush_buffer()
    return turns


def _parse_srt(raw_text: str) -> list[SpeakerTurn]:
    turns: list[SpeakerTurn] = []
    blocks = re.split(r"\r?\n\s*\r?\n", raw_text.replace("\r\n", "\n").strip())
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines or lines[0].startswith("NOTE") or lines[0].startswith("#"):
            continue
        ts: str | None = None
        content_lines: list[str] = []
        for idx, line in enumerate(lines):
            if idx == 0 and re.fullmatch(r"\d+", line):
                continue
            ts_match = re.match(r"^(\d{2}:\d{2}:\d{2})(?:,\d+)?\s*-->\s*", line)
            if ts_match:
                ts = ts_match.group(1)
                continue
            content_lines.append(line)
        body = " ".join(content_lines).strip()
        if not body:
            continue
        colon_match = re.match(r"^([^:]{1,60}):\s+(.+)$", body)
        if colon_match:
            speaker = colon_match.group(1).strip()
            text = colon_match.group(2).strip()
        else:
            speaker = "Speaker"
            text = body
        turns.append(SpeakerTurn(index=len(turns) + 1, speaker=speaker, timestamp=ts, text=text))
    return turns


def _parse_txt(raw_text: str) -> list[SpeakerTurn]:
    turns: list[SpeakerTurn] = []
    for raw_line in raw_text.replace("\r\n", "\n").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("NOTE "):
            continue
        m_bracket = re.match(r"^\[(\d{2}:\d{2}(?::\d{2})?)\]\s+([^:]{1,60}):\s+(.+)$", line)
        if m_bracket:
            turns.append(
                SpeakerTurn(
                    index=len(turns) + 1,
                    timestamp=m_bracket.group(1).strip(),
                    speaker=m_bracket.group(2).strip(),
                    text=m_bracket.group(3).strip(),
                )
            )
            continue
        m_paren = re.match(r"^([^(]{1,50})\((\d{2}:\d{2}(?::\d{2})?)\):\s+(.+)$", line)
        if m_paren:
            turns.append(
                SpeakerTurn(
                    index=len(turns) + 1,
                    speaker=m_paren.group(1).strip(),
                    timestamp=m_paren.group(2).strip(),
                    text=m_paren.group(3).strip(),
                )
            )
            continue
        m_plain = re.match(r"^([A-Za-z][A-Za-z0-9 ._()\-]{0,50}):\s+(.+)$", line)
        if m_plain and not line.upper().startswith(("NOTE:", "URL:")):
            turns.append(
                SpeakerTurn(
                    index=len(turns) + 1,
                    speaker=m_plain.group(1).strip(),
                    timestamp=None,
                    text=m_plain.group(2).strip(),
                )
            )
            continue
        if turns:
            turns[-1].text = f"{turns[-1].text}\n{line}".strip()
        else:
            turns.append(SpeakerTurn(index=1, speaker="Speaker", timestamp=None, text=line))
    return turns


def _infer_topic_label(chunk_turns: list[SpeakerTurn], chunk_index: int, total_turns: int) -> str:
    if not chunk_turns:
        return f"segment-{chunk_index}"
    joined = " ".join(t.text.lower() for t in chunk_turns)
    tags: list[str] = []
    if chunk_turns[0].index <= 5:
        tags.append("opening")
    elif chunk_turns[-1].index >= max(1, total_turns - 4):
        tags.append("closing")
    else:
        tags.append("middle")
    for kw, label in (
        ("ssl", "ssl-domain"),
        ("stripe", "billing-stripe"),
        ("webhook", "webhooks"),
        ("refund", "refund-policy"),
        ("redirect", "redirects"),
        ("moderation", "moderation"),
        ("csv", "csv-import"),
        ("css", "design-css"),
        ("sap", "erp-custom"),
        ("okta", "sso-custom"),
    ):
        if kw in joined and label not in tags:
            tags.append(label)
        if len(tags) >= 3:
            break
    return "-".join(tags)


def _format_turn_line(turn: SpeakerTurn) -> str:
    ts_part = f"[{turn.timestamp}] " if turn.timestamp else ""
    return f"{ts_part}{turn.speaker}: {turn.text}"


def _build_chunks(
    turns: list[SpeakerTurn],
    *,
    target_words: int,
    overlap_turns: int,
) -> list[TranscriptChunk]:
    if not turns:
        return []
    chunks: list[TranscriptChunk] = []
    start = 0
    total_turns = len(turns)

    while start < total_turns:
        words = 0
        end = start
        while end < total_turns:
            turn_words = len(turns[end].text.split())
            if end > start and words + turn_words > target_words:
                break
            words += turn_words
            end += 1
        chunk_turns = turns[start:end]
        formatted = "\n".join(_format_turn_line(t) for t in chunk_turns)
        chunk_idx = len(chunks) + 1
        chunks.append(
            TranscriptChunk(
                chunk_id=f"chunk-{chunk_idx:03d}",
                topic_label=_infer_topic_label(chunk_turns, chunk_idx, total_turns),
                turn_start=chunk_turns[0].index,
                turn_end=chunk_turns[-1].index,
                word_count=sum(len(t.text.split()) for t in chunk_turns),
                text=formatted,
            )
        )
        if end >= total_turns:
            break
        step_back = min(overlap_turns, max(0, end - start - 1))
        next_start = end - step_back
        start = next_start if next_start > start else end
    return chunks


def run_intake(
    *,
    filename: str,
    raw_text: str,
    provenance: Provenance | None = None,
    chunk_target_words: int = 900,
    chunk_overlap_turns: int = 2,
) -> IntakeOutput:
    """Parse transcript lines cleanly into normalized turns and overlapping chunks."""
    fmt = detect_transcript_format(filename, raw_text)
    resolved_provenance = detect_provenance(filename, raw_text, explicit=provenance)
    if fmt == "vtt":
        turns = _parse_vtt(raw_text)
    elif fmt == "srt":
        turns = _parse_srt(raw_text)
    else:
        turns = _parse_txt(raw_text)

    speakers: list[str] = []
    budget_hints: list[str] = []
    injection_alerts: list[str] = []
    total_words = len(raw_text.split())

    for turn in turns:
        if turn.speaker not in speakers:
            speakers.append(turn.speaker)
        low = turn.text.lower()
        for pat, desc in _INJECTION_SIGNAL_PATTERNS:
            if re.search(pat, low) and desc not in injection_alerts:
                injection_alerts.append(f"Turn {turn.index} ({turn.speaker}): {desc}")
        if _BUDGET_PATTERN.search(turn.text) and "budget" in low or "$" in turn.text:
            snippet = " ".join(turn.text.split())[:180]
            if snippet not in budget_hints:
                budget_hints.append(f"{turn.speaker}: {snippet}")

    chunks = _build_chunks(
        turns,
        target_words=chunk_target_words,
        overlap_turns=chunk_overlap_turns,
    )
    return IntakeOutput(
        transcript_format=fmt,
        provenance=resolved_provenance,
        total_words=total_words,
        speakers=speakers,
        turns=turns,
        chunks=chunks,
        budget_hints=budget_hints,
        injection_alerts=injection_alerts,
    )
