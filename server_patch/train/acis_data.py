"""Build annotation-compatible inverse questions using only localization fit rows."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from string import ascii_uppercase


@dataclass(frozen=True)
class Anchor:
    source_id: str
    video_id: str
    video_path: str
    duration: float
    query: str
    span: tuple[float, float]
    prompt: str | None = None
    answer: str | None = None


@dataclass(frozen=True)
class Question:
    options: tuple[str, ...]
    scores: tuple[float, ...]
    accepted: tuple[bool, ...]
    source_index: int
    prompt: str


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing or empty {field}")
    return value.strip()


def _identifier(value, field):
    if type(value) is int:
        return str(value)
    return _text(value, field)


def _number(value, field):
    if isinstance(value, bool):
        raise ValueError(f"invalid {field}")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid {field}") from exc
    if not math.isfinite(result):
        raise ValueError(f"non-finite {field}")
    return result


def _message_text(message):
    content = message.get("content")
    if isinstance(content, list):
        content = " ".join(
            _text(item.get("text"), "text fragment")
            for item in content if isinstance(item, dict) and item.get("type") == "text"
        )
    _text(content, "message content")
    return content


def _localization_text(row):
    prompt, answer = row.get("prompt"), row.get("answer")
    if "messages" in row:
        messages = row["messages"]
        if (not isinstance(messages, list) or len(messages) != 2
                or not all(isinstance(m, dict) for m in messages)
                or [m.get("role") for m in messages] != ["user", "assistant"]):
            raise ValueError("expected one user and one assistant message")
        if prompt is not None or answer is not None:
            raise ValueError("supply messages or prompt/answer, not both")
        prompt, answer = map(_message_text, messages)
    if prompt is not None:
        prompt = _text(_text(prompt, "prompt").replace("<video>", ""), "prompt")
    if answer is not None:
        # Validate without stripping whitespace that may alter answer tokens.
        _text(answer, "answer")
    query = row.get("query")
    if query is None and prompt:
        # Never turn the whole instruction or the assistant's answer into an option.
        match = re.search(r"\bevent\s*:\s*(.+)$", prompt, flags=re.I)
        if match:
            query = match.group(1)
    query = _text(query, "query")
    if "<video>" in query or not _group_key(query):
        raise ValueError("invalid query text")
    return query, prompt, answer


def _group_key(text):
    return " ".join(text.lower().split()).rstrip(". ")


def _parse_anchor(row):
    if not isinstance(row, dict):
        raise ValueError("an anchor must be an object")
    if "split" in row and str(row["split"]).strip().lower() not in {
        "fit", "train", "training", "train_fit",
    }:
        raise ValueError("only training fit anchors are allowed")
    path = row.get("video_path")
    if path is None:
        videos = row.get("videos")
        if not isinstance(videos, list) or len(videos) != 1:
            raise ValueError("expected video_path or a single entry in videos")
        path = videos[0]
    duration = _number(row.get("duration"), "duration")
    span = row.get("span", row.get("gt_span"))
    if not isinstance(span, (list, tuple)) or len(span) != 2:
        raise ValueError("expected a single [start, end] span")
    start, end = (_number(v, "span") for v in span)
    if not 0 <= start < end <= duration:
        raise ValueError("span must satisfy 0 <= start < end <= duration")
    query, prompt, answer = _localization_text(row)
    return Anchor(
        _identifier(row.get("source_id"), "source_id"),
        _identifier(row.get("video_id"), "video_id"),
        _text(path, "video_path"), duration, query, (start, end), prompt, answer,
    )


def parse_anchors(rows) -> list[Anchor]:
    """Validate a localization fit split, preserving its training order."""
    anchors = []
    ids = set()
    videos = {}
    for index, row in enumerate(rows, 1):
        try:
            anchor = _parse_anchor(row)
            if anchor.source_id in ids:
                raise ValueError(f"duplicate source_id {anchor.source_id!r}")
            ids.add(anchor.source_id)
            metadata = (anchor.video_path, anchor.duration)
            if videos.setdefault(anchor.video_id, metadata) != metadata:
                raise ValueError(f"inconsistent path or duration for {anchor.video_id!r}")
            anchors.append(anchor)
        except ValueError as exc:
            raise ValueError(f"fit record {index}: {exc}") from exc
    if not anchors:
        raise ValueError("empty fit split")
    return anchors


def load_anchors(path) -> list[Anchor]:
    """Read a UTF-8 JSON array or JSON Lines file."""
    text = Path(path).read_text(encoding="utf-8-sig")
    if text.lstrip().startswith("["):
        return parse_anchors(json.loads(text))
    return parse_anchors(json.loads(line) for line in text.splitlines() if line.strip())


def _iou(a, b):
    overlap = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    return overlap / (max(a[1], b[1]) - min(a[0], b[0]))


def _rank(seed, purpose, source_id, option_id):
    payload = json.dumps([seed, purpose, source_id, option_id], separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).digest(), option_id


def build_questions(anchors, *, seed=42, tau=0.7) -> list[Question]:
    """Return one inverse question per anchor, including zero-loss cases."""
    tau = _number(tau, "tau")
    if not 0 <= tau <= 1:
        raise ValueError("tau must be in [0, 1]")
    anchors = list(anchors)
    groups = defaultdict(lambda: defaultdict(list))
    for row in sorted(anchors, key=lambda a: a.source_id):
        groups[row.video_id][_group_key(row.query)].append(row)

    questions = []
    for row in anchors:
        video = groups[row.video_id]
        source = _group_key(row.query)

        def rank(key, purpose):
            return _rank(seed, purpose, row.source_id, video[key][0].source_id)

        keys = list(video)
        if len(keys) > len(ascii_uppercase):
            # Keep the source. Use independent hashes for sampling and ordering
            # so its letter cannot be deduced from the truncation rule.
            keys.remove(source)
            keys.sort(key=lambda k: rank(k, "sample"))
            keys = keys[:len(ascii_uppercase) - 1] + [source]
        keys.sort(key=lambda k: rank(k, "order"))
        options = tuple(video[key][0].query for key in keys)
        scores = tuple(max(_iou(row.span, other.span) for other in video[key]) for key in keys)
        accepted = tuple(score >= tau for score in scores)
        start, end = row.span
        lines = [f"Which event occurs in the interval [{start:.1f}, {end:.1f}] seconds?"]
        lines.extend(f"{letter}. {' '.join(option.split())}"
                     for letter, option in zip(ascii_uppercase, options))
        lines.append("Answer with a single option letter.")
        questions.append(Question(options, scores, accepted, keys.index(source), "\n".join(lines)))
    return questions
