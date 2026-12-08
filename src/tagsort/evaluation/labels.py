"""Evaluating label transcription: are the right terms filled, with the right values?

A label dataset is a folder with ``photos/`` and ``label.jsonl``, one line per photo::

    {"image": "a.jpg", "terms": {"recordedBy": "J. Smith", "eventDate": "1987-07-14"}}

``terms`` lists every term the photo supports, with its expected value (or a list of
acceptable values; ``null`` in that list accepts leaving the term out). Any other term is
expected to be left out: returning it is a false positive. Identifier terms are not scored
unless the line lists them, since the tag itself is one (``catalogNumber``,
``otherCatalogNumbers``).

For each term: correct (returned, value right), wrong (returned, value wrong), false
positive (returned, not expected), missed (expected, not returned). Answers are cached in
``predictions/`` so no photo is paid for twice.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tagsort.errors import TagSortError
from tagsort.fallback.label import DEFAULT_PROMPT, LABEL_TERMS
from tagsort.pipeline.reader import Reader

__all__ = [
    "LabelCase",
    "LabelScore",
    "load_label_dataset",
    "render_label_report",
    "run_label_dataset",
    "same_value",
    "score_label",
]

UNSCORED_BY_DEFAULT = frozenset({"catalogNumber", "otherCatalogNumbers"})

_NUMBER_TOLERANCE = {
    "decimalLatitude": 0.001,
    "decimalLongitude": 0.001,
    "minimumElevationInMeters": 2.0,
    "maximumElevationInMeters": 2.0,
    "coordinateUncertaintyInMeters": 1.0,
    "individualCount": 0.0,
}
_PEOPLE = frozenset({"recordedBy", "identifiedBy"})
# Text copied from the label: punctuation and spacing vary with the reader ("Hwy. 35" and
# "Hwy 35"), so these compare on letters and digits, and allow a small slip.
_FREE_TEXT = frozenset(
    {
        "locality",
        "verbatimLocality",
        "habitat",
        "preparations",
        "occurrenceRemarks",
        "verbatimEventDate",
        "verbatimCoordinates",
        "verbatimElevation",
    }
)
_FREE_TEXT_RATIO = 0.9


@dataclass(frozen=True)
class LabelCase:
    """One photo and what its label says."""

    image: Path
    expected: dict[str, list[str | None]]
    note: str = ""


def load_label_dataset(folder: Path) -> list[LabelCase]:
    """Read ``label.jsonl`` and check every photo exists.

    Raises:
        TagSortError: If the file is missing, a line is malformed, a term is unknown or a
            photo is missing.
    """
    path = folder / "label.jsonl"
    if not path.is_file():
        raise TagSortError(f"{path} not found")
    cases = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            image = folder / "photos" / str(raw["image"])
            terms = raw.get("terms", {})
            if not isinstance(terms, dict):
                raise TypeError("terms must be an object")
        except (ValueError, KeyError, TypeError) as error:
            raise TagSortError(f"{path}:{number}: {error}") from None
        expected: dict[str, list[str | None]] = {}
        for term, value in terms.items():
            if term not in LABEL_TERMS:
                raise TagSortError(f"{path}:{number}: unknown term {term!r}")
            values = value if isinstance(value, list) else [value]
            expected[term] = [None if item is None else str(item) for item in values]
        if not image.is_file():
            raise TagSortError(f"{path}:{number}: {image} not found")
        cases.append(LabelCase(image=image, expected=expected, note=str(raw.get("note", ""))))
    return cases


def _text(value: str) -> str:
    text = unicodedata.normalize("NFKC", value).casefold()
    text = re.sub(r"\s+", " ", text).strip()
    return text.strip(" .,;:")


def _letters(value: str) -> str:
    return "".join(char for char in _text(value) if char.isalnum())


def _people(value: str) -> list[frozenset[str]]:
    people = re.split(r"\s*(?:\||&|\+|;|,| and | et )\s*", value)
    return [
        frozenset(token for token in re.split(r"[\s.]+", _text(person)) if token)
        for person in people
        if person.strip()
    ]


def same_value(term: str, expected: str, got: str) -> bool:
    """Whether ``got`` is an acceptable transcription of ``expected`` for ``term``."""
    if term in _NUMBER_TOLERANCE:
        try:
            a, b = float(expected), float(got)
        except ValueError:
            return False
        return math.isfinite(b) and abs(a - b) <= _NUMBER_TOLERANCE[term] + 1e-9
    if term in _PEOPLE:
        return sorted(_people(expected), key=sorted) == sorted(_people(got), key=sorted)
    if term == "countryCode":
        return expected.strip().upper() == got.strip().upper()
    if term in _FREE_TEXT:
        want, read = _letters(expected), _letters(got)
        return want == read or difflib.SequenceMatcher(None, want, read).ratio() >= _FREE_TEXT_RATIO
    return _text(expected) == _text(got)


@dataclass
class LabelScore:
    """Counts for one term, or for all."""

    correct: int = 0
    wrong: int = 0
    false_positive: int = 0
    missed: int = 0

    @property
    def returned(self) -> int:
        """Terms the provider filled."""
        return self.correct + self.wrong + self.false_positive

    @property
    def precision(self) -> float | None:
        """Right values among those returned."""
        return self.correct / self.returned if self.returned else None

    @property
    def recall(self) -> float | None:
        """Right values among those the labels hold."""
        expected = self.correct + self.wrong + self.missed
        return self.correct / expected if expected else None

    def add(self, other: LabelScore) -> None:
        """Add another count to this one."""
        self.correct += other.correct
        self.wrong += other.wrong
        self.false_positive += other.false_positive
        self.missed += other.missed


@dataclass
class CaseResult:
    """What happened on one photo."""

    case: LabelCase
    returned: dict[str, str] = field(default_factory=dict)
    scores: dict[str, LabelScore] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    error: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0


def score_label(case: LabelCase, returned: dict[str, str]) -> CaseResult:
    """Score one photo's transcription against what its label says."""
    result = CaseResult(case=case, returned=returned)
    for term in LABEL_TERMS:
        expected = case.expected.get(term)
        got = returned.get(term)
        if expected is None and term in UNSCORED_BY_DEFAULT:
            continue
        score = LabelScore()
        if expected is None:
            if got is not None:
                score.false_positive = 1
                result.problems.append(f"false positive {term} = {got!r}")
        elif got is None:
            if None not in expected:
                score.missed = 1
                result.problems.append(f"missed {term} (expected {expected[0]!r})")
        elif any(value is not None and same_value(term, value, got) for value in expected):
            score.correct = 1
        elif [value for value in expected if value is not None]:
            score.wrong = 1
            result.problems.append(f"wrong {term} = {got!r} (expected {expected[0]!r})")
        else:
            score.false_positive = 1
            result.problems.append(f"false positive {term} = {got!r}")
        result.scores[term] = score
    return result


def _cache_key(image: Path, prompt: str | None) -> str:
    # TagSort's own prompt by its text, so a new version is asked again.
    digest = hashlib.sha256((prompt or DEFAULT_PROMPT).encode()).hexdigest()[:10]
    return f"{image.name}.{digest}.json"


def run_label_dataset(
    cases: Iterable[LabelCase],
    *,
    reader: Reader,
    prompt: str | None,
    cache: Path,
    force: bool = False,
    workers: int = 8,
    progress: Callable[[int, int], None] | None = None,
) -> list[CaseResult]:
    """Transcribe each photo's label (or reuse the cached answer) and score it."""
    items = list(cases)
    cache.mkdir(parents=True, exist_ok=True)

    def one(case: LabelCase) -> CaseResult:
        path = cache / _cache_key(case.image, prompt)
        if path.is_file() and not force:
            data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        else:
            data = reader.read_label(case.image, prompt=prompt).to_dict()
            path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        label = data.get("label") or {}
        returned = {
            str(entry["term"]): str(entry["value"])
            for entry in label.get("terms", [])
            if isinstance(entry, dict)
        }
        result = score_label(case, returned)
        if "error" in label:
            result.error = str(label["error"].get("reason"))
        usage = data.get("api_usage") or {}
        result.input_tokens = int(usage.get("input_tokens", 0))
        result.output_tokens = int(usage.get("output_tokens", 0))
        return result

    done = 0
    results: list[CaseResult] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for result in pool.map(one, items):
            results.append(result)
            done += 1
            if progress:
                progress(done, len(items))
    return results


def _percent(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f} %"


def render_label_report(
    results: list[CaseResult], *, name: str, provider: str, prompt_name: str
) -> tuple[str, dict[str, Any]]:
    """The Markdown report and its JSON form."""
    by_term: dict[str, LabelScore] = {}
    total = LabelScore()
    for result in results:
        for term, score in result.scores.items():
            by_term.setdefault(term, LabelScore()).add(score)
            total.add(score)
    errors = sum(result.error is not None for result in results)
    clean = sum(not result.problems and result.error is None for result in results)
    tokens_in = sum(result.input_tokens for result in results)
    tokens_out = sum(result.output_tokens for result in results)
    lines = [
        f"# Label transcription: {name}",
        "",
        f"Provider `{provider}`, prompt `{prompt_name}`, {len(results)} photos.",
        "",
        "| | Value |",
        "| --- | --- |",
        f"| Photos with no mistake | {clean} of {len(results)} |",
        f"| Precision (right values among those returned) | {_percent(total.precision)} |",
        f"| Recall (right values among those on the labels) | {_percent(total.recall)} |",
        f"| False positives (terms the label does not support) | {total.false_positive} |",
        f"| Wrong values | {total.wrong} |",
        f"| Missed terms | {total.missed} |",
        f"| Failed answers | {errors} |",
        f"| Tokens in / out | {tokens_in} / {tokens_out} |",
        "",
        "## By term",
        "",
        "| Term | Correct | Wrong | False positive | Missed | Precision | Recall |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for term in LABEL_TERMS:
        counts = by_term.get(term)
        if counts is None or (counts.returned == 0 and counts.missed == 0):
            continue
        lines.append(
            f"| {term} | {counts.correct} | {counts.wrong} | {counts.false_positive} | "
            f"{counts.missed} | {_percent(counts.precision)} | {_percent(counts.recall)} |"
        )
    lines += ["", "## Mistakes", ""]
    for result in results:
        if result.problems or result.error:
            note = f" ({result.case.note})" if result.case.note else ""
            lines.append(f"- `{result.case.image.name}`{note}:")
            if result.error:
                lines.append(f"  - failed: {result.error}")
            lines.extend(f"  - {problem}" for problem in result.problems)
    data = {
        "name": name,
        "provider": provider,
        "prompt": prompt_name,
        "photos": len(results),
        "clean": clean,
        "errors": errors,
        "total": {
            "correct": total.correct,
            "wrong": total.wrong,
            "false_positive": total.false_positive,
            "missed": total.missed,
            "precision": total.precision,
            "recall": total.recall,
        },
        "by_term": {
            term: {
                "correct": score.correct,
                "wrong": score.wrong,
                "false_positive": score.false_positive,
                "missed": score.missed,
            }
            for term, score in by_term.items()
        },
        "tokens": {"input": tokens_in, "output": tokens_out},
    }
    return "\n".join(lines) + "\n", data
