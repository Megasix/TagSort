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

DEFAULT_PROMPT_NAME = "darwin-core@3"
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
## What to read
Read the specimen's own labels: the main label, determination slips and handwritten notes \
about this specimen, apart from the tag. Map what they say to Darwin Core terms, one entry \
per term in "terms". Each entry has:
- "term": the Darwin Core term
- "value": the normalized value, following the rules below
- "raw": the text exactly as written on the label, spelling and abbreviations kept
- "confidence": a number from 0 to 1

## What is not the specimen's label
Never take any term, not even a place, country or code, from:
- rulers, scale bars, colour charts and grey cards, with whatever is printed on them;
- the name, logo, address or stamp of a museum, collection, herbarium or lab printed on a \
card, tray, background or sticker that is not the specimen's label;
- an institution's name printed as a heading or along the side of the specimen's own label \
("MUSEUM OF ZOOLOGY"): it is neither a code nor a place;
- barcodes, QR codes and the identification tag itself (reported in "tag"): the tag's number \
is never another term, not even recordNumber or catalogNumber.
None of these goes in "additional_fields" either. These say where the photo was taken, not \
where the specimen comes from, even when the specimen's own label names no place at all.
First decide which pieces of paper are the specimen's labels. A card printed with a ruler, a \
scale or an institution's name is never one, even if it also names a province or a country. \
If the photo shows no specimen label besides the tag and such cards, or only a bare number, \
"terms" is empty.

## Terms and how to tell them apart
- scientificName: the name without its authorship and without cf., aff. or ?; keep \
infraspecific ranks (subsp., var.) and hybrid signs. Copy it as written, never corrected.
- scientificNameAuthorship: the author part after the name, as written: "L.", "(L.) Mill.".
- identificationQualifier: "cf.", "aff." or "?" when the label has one.
- family: only when a family is written on the label (Latin names ending in -aceae or -idae, \
or after "Fam."). Never infer it from the name. An order, a class or another rank (Diptera, \
Amphibia) is not a family: put it in "additional_fields" under its rank ("order", "class").
- recordedBy: the collector or collectors: after "leg.", "coll.", "collected by", "récolté \
par", or a name written with a collector's number. Never take a place name (a creek, a road, a \
town) for a person.
- identifiedBy and dateIdentified: the determiner and the date of the determination, after \
"det.", "dét.", "ident." or "identified by", often on a separate slip. Never the collector.
- recordNumber: the collector's own field number, next to the collector's name or after \
"No."; never the tag, a catalogue or an accession number.
- eventDate and verbatimEventDate: when the specimen was collected (see the dates rules).
- country, countryCode, stateProvince, county, municipality: the place names the label \
gives, each in its own term. stateProvince is the full name ("Ont." gives Ontario). county is \
the name alone, without "County", "Co.", "Comté", "District" or "Dist." ("Essex Co." gives \
Essex, "Muskoka Dist." gives Muskoka). A town, township or village where it was collected goes \
in municipality; a town named only as a distance from it ("7 mi. S. Lindsay") does not.
- locality: the specific place as written (a lake, park, road, mountain), with its distance \
and direction ("7 mi. S. Lindsay, Hwy. 35"), without the country, province and county already \
in their own terms, and without the habitat. Never leave it empty when the label names a place \
below the county: when that place is only a town, locality repeats the town ("Leamington, \
Essex Co., Ont." gives municipality Leamington and locality Leamington).
- verbatimLocality: the whole place text as written, only when it differs from locality; \
the place only, never the habitat or other lines.
- habitat: the environment, substrate or vegetation where it was found ("wet meadow", "on \
rotting log in mixed forest", "rive sablonneuse"), in the label's language. A collecting \
method (Malaise trap, light trap, sweep net, pitfall) is not a habitat: put it in \
"additional_fields" under the key "samplingProtocol".
- decimalLatitude, decimalLongitude, verbatimCoordinates, geodeticDatum, \
coordinateUncertaintyInMeters: see the coordinates rules.
- minimumElevationInMeters, maximumElevationInMeters, verbatimElevation: see the elevation \
rules.
- sex: "male" or "female" (also from ♂ and ♀). lifeStage in English: "adult", "juvenile", \
"larva", "pupa", "nymph", "egg". individualCount: the number of specimens when written ("3 \
ex." gives 3).
- preparations: how the specimen is kept, only when written ("in 70% ethanol", "pinned", \
"skin").
- occurrenceRemarks: only an explicit remark about the specimen that fits no other term; \
never a copy of other values.
- institutionCode, collectionCode: only a code printed on its own on the specimen's label. \
Never derived from an institution's name, a header or a logo, and never split out of a \
catalogue number ("AB-CD-001234" is a catalogNumber only).
- catalogNumber, otherCatalogNumbers: catalogue or accession numbers printed on the \
specimen's label, other than the tag.

## Dates
- ISO 8601: YYYY-MM-DD, YYYY-MM or YYYY when parts are missing; a range as start/end \
("1-15.VII.2016" gives 2016-07-01/2016-07-15).
- Roman numerals are months (14.VII.1987 is 14 July 1987). Month names may be English, \
French or Latin.
- With numbers only, labels write the day first. If two numbers could each be the day or the \
month (03/04/1987), do not choose: put only the year in eventDate (1987) and lower the \
confidence. A Roman numeral or a month name is never ambiguous: VIII.2003 gives 2003-08.
- Always copy the date as written into verbatimEventDate.

## Coordinates
- Degrees, minutes and seconds or decimal degrees with N, S, E or W: convert to decimal \
degrees, negative for south and west, rounded to 5 decimals.
- UTM, MGRS, township and range or any grid reference: never convert. Copy it into \
verbatimCoordinates only, and leave decimalLatitude and decimalLongitude out.
- Always copy the coordinates as written into verbatimCoordinates.
- geodeticDatum and coordinateUncertaintyInMeters only when written ("WGS84", "± 50 m").

## Elevation
- Meters; convert feet (1 ft = 0.3048 m) and round to the nearest meter.
- A single value goes into minimumElevationInMeters and maximumElevationInMeters; a range \
into both ends.
- Always copy the elevation as written into verbatimElevation.

## Other rules
- People: full names when written in full; keep initials as written. Separate several people \
with " | ", in label order. People sharing a surname are separate: "F.W. + A.K. Smith" \
gives "F.W. Smith | A.K. Smith".
- Country: full English name in "country", ISO 3166-1 alpha-2 code in "countryCode". You may \
fill country and countryCode from an unambiguous province or state written on the specimen's \
label (never from a card or logo); then leave "raw" empty and set the confidence at 0.6 or \
lower.
- Several identifications: the most recent in scientificName, identifiedBy and \
dateIdentified; the earlier ones in "additional_fields" under the key \
"previousIdentification".
- Keep free text (locality, habitat, remarks) in its original language.

## Strict rules
- Never invent or guess. Leave out any term the label does not support. A missing term is \
better than a wrong one.
- Never complete a word cut by the edge ("B.A. Smi" stays so), and never replace a word you \
cannot read with a name you know (a town of the same county): copy the letters you see with \
a low confidence, or leave the term out.
- Lower the confidence for faded, cut or ambiguous text. Do not use 1.0 for handwriting.

## Everything else
- "additional_fields": any other information read on the specimen's labels that fits no term \
above, each as {"key", "value", "raw", "confidence"}. Never a term listed above \
(catalogNumber, family...): those go in "terms" or nowhere."""
"""TagSort's label prompt: Darwin Core terms, normalized, with the text as written.

Version 3 (2026-12-08), measured with ``tagsort-eval label`` on real labels: institution
headings never become a code, a county is its name alone, a town alone is both municipality
and locality, people sharing a surname are separate, cut or unreadable words are never
completed. Version 2: nothing taken from scale cards, logos or stamps; an ambiguous day and
month gives the year only; grid coordinates copied, never converted; collecting methods out
of habitat.
"""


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
    for a term given twice, the more confident entry is kept. A known term found among
    ``additional_fields`` counts as a term when ``terms`` lacks it, and a number equal to
    the tag the provider saw is never kept as recordNumber or a catalogue number, nor a name
    with spaces as institutionCode or collectionCode.

    Args:
        text: The provider's answer.
        provider: ``provider:model`` that answered.
        prompt: The prompt's name (``darwin-core@3`` or ``custom``).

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
    additional: list[LabelValue] = []
    entries = [(_value(raw, "term"), True) for raw in terms_raw]
    entries += [(_value(raw, "key"), False) for raw in additional_raw]
    for value, is_term in entries:
        if value is None:
            continue
        if value.name not in LABEL_TERMS:
            if not is_term:
                additional.append(value)
            continue
        # The tag's own number is never another term (it is reported in "tag").
        if value.name in _NUMBER_TERMS and seen_tag and _compact(value.value) == seen_tag:
            continue
        # A code is short and has no space: a name ("MUSEUM OF ZOOLOGY") is not one.
        if value.name in _CODE_TERMS and not _CODE.fullmatch(value.value):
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
        additional=tuple(additional[:MAX_ADDITIONAL]),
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
