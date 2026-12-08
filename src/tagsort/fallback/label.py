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

from tagsort.errors import ProviderError
from tagsort.profile import Profile
from tagsort.types import LabelReading, LabelValue

__all__ = [
    "DEFAULT_PROMPT",
    "DEFAULT_PROMPT_NAME",
    "LABEL_SCHEMA",
    "LABEL_TERMS",
    "MAX_PROMPT_CHARS",
    "build_label_instructions",
    "parse_label",
]

DEFAULT_PROMPT_NAME = "darwin-core@1"
"""Name and version of :data:`DEFAULT_PROMPT`, reported in results."""

CUSTOM_PROMPT_NAME = "custom"

MAX_PROMPT_CHARS = 8000
"""Longest label prompt accepted, to keep requests and their cost bounded."""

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
## Label information
Read every label, slip and handwritten note visible in the photo, apart from the tag. \
Map what you find to Darwin Core terms, one entry per term in "terms". Each entry has:
- "term": the Darwin Core term
- "value": the normalized value, following the rules below
- "raw": the text exactly as written on the label, spelling and abbreviations kept
- "confidence": a number from 0 to 1

Use these terms when the label supports them:
- Taxon: scientificName (name without authorship), scientificNameAuthorship, family, \
identificationQualifier (cf., aff., ?)
- Identification: identifiedBy, dateIdentified
- Collection event: recordedBy, recordNumber, eventDate, verbatimEventDate
- Location: country, countryCode, stateProvince, county, municipality, locality, \
verbatimLocality
- Coordinates: decimalLatitude, decimalLongitude, verbatimCoordinates, geodeticDatum, \
coordinateUncertaintyInMeters
- Elevation: minimumElevationInMeters, maximumElevationInMeters, verbatimElevation
- Context: habitat, occurrenceRemarks, lifeStage, sex, individualCount, preparations
- Identifiers: catalogNumber, otherCatalogNumbers, institutionCode, collectionCode

## Normalization rules
- Dates: ISO 8601. Use YYYY-MM-DD, YYYY-MM or YYYY when parts are missing. Write ranges \
as start/end. Always copy the original date into verbatimEventDate.
- Coordinates: decimal degrees, negative for south and west. Convert degrees, minutes and \
seconds. Always copy the original into verbatimCoordinates.
- Elevation: meters. Convert feet (1 ft = 0.3048 m) and round to the nearest meter. \
Always copy the original into verbatimElevation.
- People: full names when written in full; keep initials as written. Separate several \
people with " | ", in label order.
- Country: full English name in "country", ISO 3166-1 alpha-2 code in "countryCode".
- Several identifications: put the most recent one in scientificName, identifiedBy and \
dateIdentified. List the earlier ones in "additional_fields" under the key \
"previousIdentification".
- Keep free text (locality, habitat, remarks) in its original language.

## Strict rules
- Never invent or guess. Leave out any term the photo does not support.
- You may fill "country" from an unambiguous state or province. Then leave "raw" empty \
and set confidence at 0.6 or lower.
- Lower the confidence for faded, cut or ambiguous text. Do not use 1.0 for handwriting.
- Do not correct a scientific name. Copy it as written; the application checks it.

## Everything else
- "additional_fields": any other information read on the photo that fits no term \
above, each as {"key", "value", "raw", "confidence"}."""
"""TagSort's label prompt: Darwin Core terms, normalized, with the text as written."""


def build_label_instructions(profile: Profile, prompt: str | None = None) -> str:
    """Return the instructions sent with the whole photo for label transcription.

    Args:
        profile: The collection's profile; its patterns help report the tag.
        prompt: The calling app's label prompt, replacing :data:`DEFAULT_PROMPT`; the
            opening (the tag) and the closing (the answer's form) stay TagSort's.

    Raises:
        ValueError: If ``prompt`` is empty or longer than :data:`MAX_PROMPT_CHARS`.
    """
    if prompt is not None:
        prompt = prompt.strip()
        if not prompt:
            raise ValueError("the label prompt is empty")
        if len(prompt) > MAX_PROMPT_CHARS:
            raise ValueError(f"the label prompt is longer than {MAX_PROMPT_CHARS} characters")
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

## Answer
- "terms": only these Darwin Core terms, at most one entry per term: \
{", ".join(LABEL_TERMS)}.
- "raw_text": the full text of every label, in reading order, with line breaks.
- Leave lists empty when nothing applies; never add text outside the JSON object."""


def parse_label(text: str, *, provider: str, prompt: str) -> LabelReading:
    """Validate a provider's JSON answer to label transcription.

    Entries with an unknown term, an empty value or an impossible confidence are dropped;
    for a term given twice, the more confident entry is kept.

    Args:
        text: The provider's answer.
        provider: ``provider:model`` that answered.
        prompt: The prompt's name (``darwin-core@1`` or ``custom``).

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

    best: dict[str, LabelValue] = {}
    for raw in terms_raw:
        value = _value(raw, "term")
        if value is None or value.name not in LABEL_TERMS:
            continue
        kept = best.get(value.name)
        if kept is None or value.confidence > kept.confidence:
            best[value.name] = value
    additional = [value for raw in additional_raw if (value := _value(raw, "key")) is not None]
    return LabelReading(
        provider=provider,
        prompt=prompt,
        tag=tag.strip(),
        terms=tuple(best[term] for term in LABEL_TERMS if term in best),
        additional=tuple(additional[:MAX_ADDITIONAL]),
        raw_text=raw_text.strip()[:MAX_RAW_TEXT_CHARS],
    )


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
