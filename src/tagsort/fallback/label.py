"""Label transcription: the answer schema, TagSort's Darwin Core prompt and answer parsing.

The whole photo goes to a vision API with instructions in three parts: a fixed opening
(what the photo is, the tag to report, the collection's tag patterns), the label prompt
(TagSort's Darwin Core prompt, or the calling app's own), and a fixed closing on the
answer's form. The answer schema never changes, whatever the prompt: an app's prompt can
change what is read, never the shape of the answer, so parsing cannot break. Values are
then checked one by one; an invalid entry is dropped, never the whole answer.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace

from tagsort.errors import ProviderError
from tagsort.profile import Profile
from tagsort.types import LabelReading, LabelValue

__all__ = [
    "DEFAULT_PROMPT",
    "DEFAULT_PROMPT_NAME",
    "LABEL_SCHEMA",
    "LABEL_TERMS",
    "MAX_LABEL_FIELDS",
    "MAX_PROMPT_CHARS",
    "OCR_HINT_LINES",
    "build_label_instructions",
    "check_label_fields",
    "ocr_hint_lines",
    "parse_label",
]

DEFAULT_PROMPT_NAME = "darwin-core@4"
"""Name and version of :data:`DEFAULT_PROMPT`, reported in results."""

CUSTOM_PROMPT_NAME = "custom"

MAX_PROMPT_CHARS = 8000
"""Longest label prompt accepted, to keep requests and their cost bounded."""

MAX_LABEL_FIELDS = 20
"""Most fields of its own an app may ask for (:func:`check_label_fields`)."""

MAX_FIELD_DESCRIPTION_CHARS = 300

_FIELD_KEY = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,39}")

OCR_HINT_LINES = 60
"""Most text recognition lines sent with the photo as hints (:func:`ocr_hint_lines`)."""

_FIELDS = """\
## Fields of this collection
Besides the terms, read these fields when the specimen's labels show them, each at most \
once in "additional_fields" under exactly the key given, with the same rules as the terms: \
never invent or guess, and leave out a field the labels do not show.
"""

_OCR_HINTS = """\
## Text recognition lines (unreliable)
A text recognizer also read the lines below on this photo, each with its confidence from \
0 to 1. It often misreads handwriting, cuts or merges lines, misses lines, and reads \
scale cards, rulers and printed headers too. Read the labels in the photo yourself. Use \
these lines only to confirm a reading you are unsure of, for example a faded or cramped \
word; never take a value from a line that the photo does not show, and never let a line \
override what you clearly see.
"""


def ocr_hint_lines(lines: Iterable[tuple[str, float]]) -> list[tuple[str, float]]:
    """The text recognition lines worth sending as hints, in the order given.

    Keeps lines with at least three letters or digits (not a ruler's lone numbers), once
    each, at most :data:`OCR_HINT_LINES`, with confidences clamped to [0, 1].
    """
    kept: list[tuple[str, float]] = []
    seen: set[str] = set()
    for text, confidence in lines:
        line = " ".join(text.split())
        if len(re.findall(r"\w", line)) < 3 or line in seen:
            continue
        seen.add(line)
        kept.append((line, min(1.0, max(0.0, float(confidence)))))
        if len(kept) == OCR_HINT_LINES:
            break
    return kept


MAX_VALUE_CHARS = 2000
MAX_RAW_TEXT_CHARS = 20000
MAX_ADDITIONAL = 30

LABEL_TERMS: tuple[str, ...] = (
    # Taxon
    "scientificName",
    "scientificNameAuthorship",
    "family",
    "identificationQualifier",
    # Identification
    "identifiedBy",
    "dateIdentified",
    # Collecting event
    "recordedBy",
    "recordNumber",
    "eventDate",
    "verbatimEventDate",
    # Location
    "country",
    "countryCode",
    "stateProvince",
    "county",
    "municipality",
    "locality",
    "verbatimLocality",
    # Coordinates
    "decimalLatitude",
    "decimalLongitude",
    "verbatimCoordinates",
    "geodeticDatum",
    "coordinateUncertaintyInMeters",
    # Elevation
    "minimumElevationInMeters",
    "maximumElevationInMeters",
    "verbatimElevation",
    # Context
    "habitat",
    "occurrenceRemarks",
    "lifeStage",
    "sex",
    "individualCount",
    "preparations",
    # Identifiers
    "catalogNumber",
    "otherCatalogNumbers",
    "institutionCode",
    "collectionCode",
)
"""Darwin Core terms a transcription may fill: the answer schema's enumeration."""


def _entry(name_key: str, name_schema: dict[str, object]) -> dict[str, object]:
    """The schema of one entry: its name under ``name_key``, then value, raw, confidence."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [name_key, "value", "raw", "confidence"],
        "properties": {
            name_key: name_schema,
            "value": {"type": "string"},
            "raw": {"type": "string"},
            "confidence": {"type": "number"},
        },
    }


# The same JSON Schema subset as ANSWER_SCHEMA, which every provider's structured output
# accepts: closed objects, every property required, no numeric or length constraints.
LABEL_SCHEMA: dict[str, object] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["tag", "terms", "additional_fields", "raw_text"],
    "properties": {
        "tag": {"type": "string"},
        "terms": {
            "type": "array",
            "items": _entry("term", {"type": "string", "enum": list(LABEL_TERMS)}),
        },
        "additional_fields": {"type": "array", "items": _entry("key", {"type": "string"})},
        "raw_text": {"type": "string"},
    },
}

DEFAULT_PROMPT = """\
## What to read
Read the specimen's own labels (main label, determination slips, handwritten notes about \
it), apart from the tag. Map what they say to Darwin Core terms, one entry per term in \
"terms":
- "term": the Darwin Core term
- "value": the normalized value, following the rules below
- "raw": the text exactly as written, spelling and abbreviations kept
- "confidence": a number from 0 to 1

## What is not the specimen's label
Never take any term, not even a place, country or code, from:
- rulers, scale bars, colour charts and grey cards, with whatever is printed on them;
- the name, logo, address or stamp of a museum, collection or lab on a card, tray, \
background or sticker that is not the specimen's label;
- an institution's name printed as a heading or along the side of the label ("MUSEUM OF \
ZOOLOGY"): neither a code, nor an abbreviation of it ("MZ"), nor a place;
- barcodes, QR codes and the tag itself (reported in "tag"): the tag's number is never \
another term, not even recordNumber or catalogNumber.
None of these goes in "additional_fields" either: they say where the photo was taken, not \
where the specimen comes from, even when its label names no place.
First decide which pieces of paper are the specimen's labels. A card printed with a ruler, a \
scale or an institution's name is never one, even if it also names a province or a country. \
If the photo shows no specimen label besides the tag and such cards, or only a bare number, \
"terms" is empty.

## Terms
- scientificName: without authorship and without cf., aff. or ?; keep subsp., var. and \
hybrid signs. As written, never corrected.
- scientificNameAuthorship: the author part, as written ("L.", "(L.) Mill.").
- identificationQualifier: "cf.", "aff." or "?" when written.
- family: only when written (Latin names ending in -aceae or -idae, or after "Fam."), never \
inferred. An order, class or other rank (Diptera, Amphibia) goes in "additional_fields" \
under its rank ("order", "class").
- recordedBy: the collectors, after "leg.", "coll.", "collected by", "récolté par", or a \
name with a collector's number. A place name (creek, road, town) is never a person.
- identifiedBy and dateIdentified: after "det.", "dét.", "ident." or "identified by", often \
on a separate slip; never the collector.
- recordNumber: the collector's field number, next to their name or after "No."; never the \
tag, a catalogue or an accession number.
- eventDate, verbatimEventDate: when it was collected (see Dates).
- country, countryCode, stateProvince, county, municipality: each place name in its own \
term. stateProvince in full ("Ont." gives Ontario). county is the name alone, without \
"County", "Co.", "Comté", "District" or "Dist." ("Essex Co." gives Essex). A town, township \
or village where it was collected is the municipality; a town named only as a distance from \
it ("7 mi. S. Lindsay") is not.
- locality: the specific place as written, with distance and direction ("7 mi. S. Lindsay, \
Hwy. 35"), without the country, province and county and without the habitat. Never empty \
when the label names a place below the county: a town alone is repeated ("Leamington, Essex \
Co." gives municipality and locality Leamington).
- verbatimLocality: the whole place text as written, only when it differs from locality.
- habitat: environment, substrate or vegetation ("wet meadow", "rive sablonneuse"), in the \
label's language. A collecting method (Malaise trap, light trap, pitfall) goes in \
"additional_fields" under "samplingProtocol".
- sex: "male" or "female" (also ♂ and ♀). lifeStage in English ("adult", "juvenile", \
"larva", "pupa", "nymph", "egg"). individualCount when written ("3 ex." gives 3).
- preparations: how it is kept, only when written ("in 70% ethanol", "pinned").
- occurrenceRemarks: only an explicit remark that fits no other term.
- institutionCode, collectionCode: only a code printed on its own; never from a name, \
heading or logo, never split out of a catalogue number ("AB-CD-001234" is a catalogNumber \
only).
- catalogNumber, otherCatalogNumbers: catalogue or accession numbers on the label, other \
than the tag.

## Dates
- ISO 8601: YYYY-MM-DD, YYYY-MM or YYYY; a range as start/end ("1-15.VII.2016" gives \
2016-07-01/2016-07-15).
- Roman numerals are months (14.VII.1987 is 14 July 1987); month names may be English, \
French or Latin.
- With numbers only, the day comes first. If two numbers could each be the day or the month \
(03/04/1987), put only the year (1987) and lower the confidence. A Roman numeral or month \
name is never ambiguous.
- Always copy the date as written into verbatimEventDate.

## Coordinates and elevation
- Degrees, minutes and seconds or decimal degrees with N, S, E or W: decimal degrees, \
negative for south and west, 5 decimals.
- UTM, MGRS, township and range or any grid: never convert; verbatimCoordinates only.
- Always copy the coordinates as written into verbatimCoordinates. geodeticDatum and \
coordinateUncertaintyInMeters only when written ("WGS84", "± 50 m").
- Elevation in meters (1 ft = 0.3048 m, rounded): a single value in both \
minimumElevationInMeters and maximumElevationInMeters, a range in each end; always copy it \
as written into verbatimElevation.

## Other rules
- People: full names when written in full, initials as written, separated with " | " in \
label order. People sharing a surname are separate: "F.W. + A.K. Smith" gives "F.W. Smith | \
A.K. Smith".
- country: full English name; countryCode: ISO 3166-1 alpha-2. You may fill both from an \
unambiguous province or state on the label (never from a card); then leave "raw" empty, \
confidence 0.6 or lower.
- Several identifications: the most recent in the terms, the earlier ones in \
"additional_fields" under "previousIdentification".
- Keep free text (locality, habitat, remarks) in its original language.

## Strict rules
- Never invent or guess; leave out any term the label does not support. A missing term is \
better than a wrong one.
- Never complete a word cut by the edge ("B.A. Smi" stays so), nor replace a word you cannot \
read with a name you know (a town of the same county): copy the letters you see with a low \
confidence, or leave it out.
- Lower the confidence for faded, cut or ambiguous text; never 1.0 for handwriting.
- "additional_fields": other information on the specimen's labels that fits no term, each as \
{"key", "value", "raw", "confidence"}; never a term listed above."""
"""TagSort's label prompt: Darwin Core terms, normalized, with the text as written.

Version 4 (2026-12-08): version 3 said in 6,400 characters instead of 8,000, so an app can
add to it within the limit, and abbreviations of a heading are not codes either. Version 3,
measured with ``tagsort-eval label`` on real labels: institution
headings never become a code, a county is its name alone, a town alone is both municipality
and locality, people sharing a surname are separate, cut or unreadable words are never
completed. Version 2: nothing taken from scale cards, logos or stamps; an ambiguous day and
month gives the year only; grid coordinates copied, never converted; collecting methods out
of habitat.
"""


def check_label_fields(fields: Mapping[str, str]) -> tuple[tuple[str, str], ...]:
    """Validate the app's own label fields: key and description pairs, in order.

    A key is a letter then letters, digits or underscores (at most 40), unique whatever
    its case and never one of :data:`LABEL_TERMS` (those are read as terms anyway); a
    description says in one line, at most 300 characters, what to read.

    Raises:
        ValueError: If there are more than :data:`MAX_LABEL_FIELDS` fields, or a key or a
            description is invalid.
    """
    if len(fields) > MAX_LABEL_FIELDS:
        raise ValueError(f"at most {MAX_LABEL_FIELDS} label fields may be asked for")
    terms = {term.casefold() for term in LABEL_TERMS}
    seen: set[str] = set()
    checked: list[tuple[str, str]] = []
    for key, description in fields.items():
        if not isinstance(key, str) or not _FIELD_KEY.fullmatch(key):
            raise ValueError(
                f"label field key {key!r} must be a letter then letters, digits or "
                "underscores, at most 40"
            )
        folded = key.casefold()
        if folded in terms:
            raise ValueError(f"label field {key!r} is a Darwin Core term, read as a term")
        if folded in seen:
            raise ValueError(f"label field {key!r} is given twice")
        seen.add(folded)
        text = " ".join(description.split()) if isinstance(description, str) else ""
        if not text:
            raise ValueError(f"label field {key!r} has no description")
        if len(text) > MAX_FIELD_DESCRIPTION_CHARS:
            raise ValueError(
                f"label field {key!r}: its description is longer than "
                f"{MAX_FIELD_DESCRIPTION_CHARS} characters"
            )
        checked.append((key, text))
    return tuple(checked)


def build_label_instructions(
    profile: Profile,
    prompt: str | None = None,
    ocr_lines: Sequence[tuple[str, float]] = (),
    fields: Mapping[str, str] | None = None,
) -> str:
    """Return the instructions sent with the whole photo for label transcription.

    Args:
        profile: The collection's profile; its patterns help report the tag.
        prompt: The calling app's label prompt, replacing :data:`DEFAULT_PROMPT`; the
            opening (the tag) and the closing (the answer's form) stay TagSort's.
        ocr_lines: Lines a local text recognizer read on the photo, with their
            confidence, sent as unreliable hints (:func:`ocr_hint_lines` picks them).
        fields: The app's own fields to read besides the terms, key to description
            (:func:`check_label_fields`); they come back in ``additional_fields`` under
            these keys.

    Raises:
        ValueError: If ``prompt`` is empty or longer than :data:`MAX_PROMPT_CHARS`, or
            ``fields`` are invalid.
    """
    if prompt is not None:
        prompt = prompt.strip()
        if not prompt:
            raise ValueError("the label prompt is empty")
        if len(prompt) > MAX_PROMPT_CHARS:
            raise ValueError(f"the label prompt is longer than {MAX_PROMPT_CHARS} characters")
    own = check_label_fields(fields or {})
    asked = (
        "\n" + _FIELDS + "\n".join(f"- {key}: {text}" for key, text in own) + "\n" if own else ""
    )
    lines = ocr_hint_lines(ocr_lines)
    hints = (
        "\n"
        + _OCR_HINTS
        + "\n".join(f"- {text} ({confidence:.2f})" for text, confidence in lines)
        + "\n"
        if lines
        else ""
    )
    patterns = "\n".join(f"- {tag.id}: {tag.pattern}" for tag in profile.tags)
    formats = (
        f"In this collection, tag texts follow these regular expressions:\n{patterns}\n"
        if patterns
        else ""
    )
    return f"""\
You read photos of natural history specimens and their labels. Answer with one JSON \
object that follows the given schema, and nothing else.

## Tag
The specimen carries an identification tag: a small label, handwritten or printed, with \
its number. Put its text in "tag", exactly as written, keeping case, spaces and \
punctuation; never correct, complete or guess characters you cannot see. Empty string if \
there is no tag or it cannot be read.
{formats}
{prompt or DEFAULT_PROMPT}
{asked}{hints}
## Answer
- "terms": only these Darwin Core terms, at most one entry per term: \
{", ".join(LABEL_TERMS)}.
- "raw_text": the full text of every label, in reading order, with line breaks.
- Leave lists empty when nothing applies; never add text outside the JSON object."""


def parse_label(
    text: str, *, provider: str, prompt: str, fields: Iterable[str] = ()
) -> LabelReading:
    """Validate a provider's JSON answer to label transcription.

    Entries with an unknown term, an empty value or an impossible confidence are dropped;
    for a term given twice, the more confident entry is kept. A known term found among
    ``additional_fields`` counts as a term when ``terms`` lacks it, and a number equal to
    the tag the provider saw is never kept as recordNumber or a catalogue number, nor a name, or a
    code not printed as such, as institutionCode or collectionCode.

    Args:
        text: The provider's answer.
        provider: ``provider:model`` that answered.
        prompt: The prompt's name (``darwin-core@4`` or ``custom``).
        fields: The keys of the app's own fields asked for: an additional field under
            one of them, whatever its case, takes the key as asked, keeps its most
            confident entry and comes first in ``additional``.

    Raises:
        ProviderError: With reason ``invalid_response`` if the answer is not a JSON object
            with the schema's fields.
    """
    name = provider.partition(":")[0]
    try:
        data = json.loads(text)
        if not isinstance(data, dict):
            raise TypeError("the answer is not an object")
        tag, raw_text = data["tag"], data["raw_text"]
        terms_raw, additional_raw = data["terms"], data["additional_fields"]
        if not isinstance(tag, str) or not isinstance(raw_text, str):
            raise TypeError("tag and raw_text must be strings")
        if not isinstance(terms_raw, list) or not isinstance(additional_raw, list):
            raise TypeError("terms and additional_fields must be lists")
    except (ValueError, KeyError, TypeError) as error:
        raise ProviderError(
            f"label answer does not follow the expected schema: {error}",
            provider=name,
            reason="invalid_response",
        ) from None

    seen_tag = _compact(tag)
    best: dict[str, LabelValue] = {}
    asked = {key.casefold(): key for key in fields}
    own: dict[str, LabelValue] = {}
    additional: list[LabelValue] = []
    entries = [(_value(raw, "term"), True) for raw in terms_raw]
    entries += [(_value(raw, "key"), False) for raw in additional_raw]
    for value, is_term in entries:
        if value is None:
            continue
        if value.name not in LABEL_TERMS:
            key = asked.get(value.name.casefold())
            if key is not None:
                kept_own = own.get(key)
                if kept_own is None or value.confidence > kept_own.confidence:
                    own[key] = replace(value, name=key)
            elif not is_term:
                additional.append(value)
            continue
        # The tag's own number is never another term (it is reported in "tag").
        if value.name in _NUMBER_TERMS and seen_tag and _compact(value.value) == seen_tag:
            continue
        # A code is short and has no space: a name ("MUSEUM OF ZOOLOGY") is not one.
        # and it is printed as such: "NMC" read from "NATIONAL MUSEUM OF ..." is not one.
        if value.name in _CODE_TERMS and not (
            _CODE.fullmatch(value.value) and _CODE.fullmatch(value.raw)
        ):
            continue
        # A known term put among the other fields counts as a term, after the terms.
        kept = best.get(value.name)
        if kept is None or (is_term and value.confidence > kept.confidence):
            best[value.name] = value
    return LabelReading(
        provider=provider,
        prompt=prompt,
        tag=tag.strip(),
        terms=tuple(best[term] for term in LABEL_TERMS if term in best),
        additional=(
            *(own[key] for key in asked.values() if key in own),
            *additional[:MAX_ADDITIONAL],
        ),
        raw_text=raw_text.strip()[:MAX_RAW_TEXT_CHARS],
    )


_NUMBER_TERMS = frozenset({"recordNumber", "catalogNumber", "otherCatalogNumbers"})
_CODE_TERMS = frozenset({"institutionCode", "collectionCode"})
_CODE = re.compile(r"[^\s]{1,20}")


def _compact(text: str) -> str:
    """A number as compared with the tag: no spaces or dashes, in capitals."""
    return re.sub(r"[\s\-_./]+", "", text).upper()


def _value(raw: object, name_key: str) -> LabelValue | None:
    """One entry of ``terms`` or ``additional_fields``, or ``None`` if unusable."""
    if not isinstance(raw, dict):
        return None
    name, value, written, confidence = (
        raw.get(name_key),
        raw.get("value"),
        raw.get("raw"),
        raw.get("confidence"),
    )
    if not isinstance(name, str) or not isinstance(value, str):
        return None
    if isinstance(confidence, bool) or not isinstance(confidence, int | float):
        return None
    if not math.isfinite(confidence):
        return None
    name, value = name.strip(), value.strip()
    if not name or not value:
        return None
    return LabelValue(
        name=name[:100],
        value=value[:MAX_VALUE_CHARS],
        raw=written.strip()[:MAX_VALUE_CHARS] if isinstance(written, str) else "",
        confidence=min(max(float(confidence), 0.0), 1.0),
    )
