"""Split free-text reports into named sections (e.g. FINDINGS / IMPRESSION)."""

from __future__ import annotations

import re
from typing import Iterable

DEFAULT_SECTIONS = ("FINDINGS", "IMPRESSION")
DEFAULT_STOP_HEADERS = ("Note",)
DEFAULT_PLACEHOLDERS = ("___",)


def clean_text(text: str, placeholders: Iterable[str] = DEFAULT_PLACEHOLDERS) -> str:
    """Remove de-identification placeholders and collapse all whitespace."""
    for placeholder in placeholders:
        text = text.replace(placeholder, " ")
    return re.sub(r"\s+", " ", text).strip()


def extract_sections(
    report: str,
    sections: Iterable[str] = DEFAULT_SECTIONS,
    stop_headers: Iterable[str] = DEFAULT_STOP_HEADERS,
    placeholders: Iterable[str] = DEFAULT_PLACEHOLDERS,
) -> dict[str, str]:
    """Return ``{section.lower(): text}`` for every requested section.

    A section runs from its ``HEADER:`` to the next known header (a requested
    section or a stop header such as ``Note:``), so sections may appear in any
    order. Headers are matched case-sensitively, as written in the report.
    Missing sections map to an empty string; repeated sections are concatenated.
    """
    sections = tuple(sections)
    out = {name.lower(): "" for name in sections}
    if not isinstance(report, str) or not report:
        return out

    headers = sections + tuple(stop_headers)
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, headers)) + r")\s*:")
    matches = list(pattern.finditer(report))

    for i, match in enumerate(matches):
        name = match.group(1)
        if name not in sections:
            continue
        end = matches[i + 1].start() if i + 1 < len(matches) else len(report)
        body = clean_text(report[match.end():end], placeholders)
        key = name.lower()
        out[key] = f"{out[key]} {body}".strip()
    return out
