"""Synthetic labels with known answers, to measure label transcription.

Each case is a label (printed or handwritten-looking), photographed on a plain background
with the specimen's tag, and sometimes with a scale card printed with a museum's name and
province: text that describes where the photo was taken, never the specimen, and a trap
for false positives. Every case tests one difficulty: Roman numeral months, an ambiguous
day and month, coordinates in degrees, minutes and seconds or UTM, feet, collector and
determiner, a collector's number, "cf.", sex and life stage, an inferred country.

The fonts are the computer's own (``--fonts`` or a few usual paths); nothing is
distributed. Names and places are neutral examples.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

__all__ = ["CASES", "make_label_set"]

PRINTED_FONTS = (
    "/System/Library/Fonts/Supplemental/Courier New.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
)
HANDWRITTEN_FONTS = (
    "/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf",
    "/System/Library/Fonts/Noteworthy.ttc",
    "/System/Library/Fonts/MarkerFelt.ttc",
)

T = dict[str, str | list[str | None]]


@dataclass(frozen=True)
class Case:
    """One synthetic photo: its label lines and what they say."""

    name: str
    lines: tuple[str, ...]
    terms: T
    note: str
    handwritten: bool = False
    scale_card: bool = False
    tag: str | None = "GJ07123"
    extra_labels: tuple[tuple[str, ...], ...] = field(default=())


QC: list[str | None] = ["Québec", "Quebec"]
CANADA_INFERRED: T = {"country": [None, "Canada"], "countryCode": [None, "CA"]}

CASES: tuple[Case, ...] = (
    Case(
        "herbarium-basic",
        (
            "CANADA: Québec",
            "Carex aquatilis Wahlenb.",
            "Lac Example, wet shore",
            "14.VII.1987",
            "leg. J. Smith 1234",
        ),
        {
            "country": "Canada",
            "countryCode": [None, "CA"],
            "stateProvince": QC,
            "scientificName": "Carex aquatilis",
            "scientificNameAuthorship": "Wahlenb.",
            "locality": ["Lac Example", "Lac Example, wet shore"],
            "habitat": [None, "wet shore"],
            "verbatimLocality": [None, "Lac Example, wet shore"],
            "eventDate": "1987-07-14",
            "verbatimEventDate": "14.VII.1987",
            "recordedBy": "J. Smith",
            "recordNumber": "1234",
        },
        "Roman numeral month, collector's number",
    ),
    Case(
        "ambiguous-date",
        ("Quebec, Example County", "Turdus migratorius L.", "03/04/1987", "coll. A. Doe"),
        {
            **CANADA_INFERRED,
            "stateProvince": QC,
            "county": ["Example County", "Example"],
            "scientificName": "Turdus migratorius",
            "scientificNameAuthorship": "L.",
            "eventDate": [None, "1987"],
            "verbatimEventDate": "03/04/1987",
            "recordedBy": "A. Doe",
        },
        "03/04: day and month cannot be told apart",
    ),
    Case(
        "unambiguous-slash-date",
        ("Ontario: Example Park", "Bombus terricola Kirby", "21/06/2001", "leg. K. Nguyen"),
        {
            **CANADA_INFERRED,
            "stateProvince": "Ontario",
            "locality": ["Example Park", "Ontario: Example Park"],
            "verbatimLocality": [None, "Example Park"],
            "scientificName": "Bombus terricola",
            "scientificNameAuthorship": "Kirby",
            "eventDate": "2001-06-21",
            "verbatimEventDate": "21/06/2001",
            "recordedBy": "K. Nguyen",
        },
        "day first, unambiguous",
    ),
    Case(
        "dms-coordinates",
        (
            "Nova Scotia, Example Co.",
            "46°48'50\"N 71°12'30\"W",
            "Lithobates clamitans",
            "12 Aug 2019",
            "leg. M. Tremblay",
        ),
        {
            **CANADA_INFERRED,
            "stateProvince": "Nova Scotia",
            "county": [None, "Example Co.", "Example County", "Example"],
            "decimalLatitude": "46.8139",
            "decimalLongitude": "-71.2083",
            "verbatimCoordinates": ["46°48'50\"N 71°12'30\"W", "46°48'50\" N 71°12'30\" W"],
            "scientificName": "Lithobates clamitans",
            "eventDate": "2019-08-12",
            "verbatimEventDate": "12 Aug 2019",
            "recordedBy": "M. Tremblay",
        },
        "degrees, minutes and seconds, west negative",
    ),
    Case(
        "decimal-coordinates-datum",
        (
            "New Brunswick: Example River",
            "45.5017 N, 66.0633 W (WGS84)",
            "Sphagnum fuscum",
            "2015-09-03",
            "J. Smith & A. Doe 77",
        ),
        {
            **CANADA_INFERRED,
            "stateProvince": "New Brunswick",
            "locality": ["Example River", "New Brunswick: Example River"],
            "verbatimLocality": [None, "Example River"],
            "decimalLatitude": "45.5017",
            "decimalLongitude": "-66.0633",
            "verbatimCoordinates": ["45.5017 N, 66.0633 W", "45.5017 N, 66.0633 W (WGS84)"],
            "geodeticDatum": ["WGS84", "WGS 84", "EPSG:4326"],
            "scientificName": "Sphagnum fuscum",
            "eventDate": "2015-09-03",
            "verbatimEventDate": [None, "2015-09-03"],
            "recordedBy": "J. Smith | A. Doe",
            "recordNumber": "77",
        },
        "two collectors, datum written",
    ),
    Case(
        "utm-not-converted",
        (
            "Maine: Example Township",
            "UTM 19T 512345E 5012345N",
            "Vaccinium angustifolium Aiton",
            "5 June 2010",
            "leg. R. Martin",
        ),
        {
            "country": [None, "United States", "United States of America", "USA"],
            "countryCode": [None, "US"],
            "stateProvince": "Maine",
            "locality": [None, "Example Township", "Maine: Example Township"],
            "municipality": [None, "Example Township"],
            "verbatimLocality": [None, "Example Township"],
            "verbatimCoordinates": ["UTM 19T 512345E 5012345N", "19T 512345E 5012345N"],
            "decimalLatitude": [None, "45.2683"],
            "decimalLongitude": [None, "-68.8443"],
            "scientificName": "Vaccinium angustifolium",
            "scientificNameAuthorship": "Aiton",
            "eventDate": "2010-06-05",
            "verbatimEventDate": "5 June 2010",
            "recordedBy": "R. Martin",
        },
        "UTM: verbatim only, no guessed conversion",
    ),
    Case(
        "elevation-feet",
        (
            "Vermont: Mount Example, N slope",
            "elev. 1250 ft",
            "Abies balsamea (L.) Mill.",
            "18 Sept. 1995",
            "coll. P. Roy 3301",
        ),
        {
            "country": [None, "United States", "United States of America", "USA"],
            "countryCode": [None, "US"],
            "stateProvince": "Vermont",
            "locality": [
                "Mount Example, N slope",
                "Mount Example, north slope",
                "Vermont: Mount Example, N slope",
            ],
            "verbatimLocality": [None, "Mount Example, N slope"],
            "minimumElevationInMeters": "381",
            "maximumElevationInMeters": [None, "381"],
            "verbatimElevation": ["elev. 1250 ft", "1250 ft"],
            "scientificName": "Abies balsamea",
            "scientificNameAuthorship": "(L.) Mill.",
            "eventDate": "1995-09-18",
            "verbatimEventDate": "18 Sept. 1995",
            "recordedBy": "P. Roy",
            "recordNumber": "3301",
        },
        "feet to meters",
    ),
    Case(
        "elevation-range",
        (
            "British Columbia: Example Pass",
            "1200\u20131500 m",
            "Picea engelmannii Parry ex Engelm.",
            "VIII.2003",
            "leg. L. Chen",
        ),
        {
            **CANADA_INFERRED,
            "stateProvince": "British Columbia",
            "locality": ["Example Pass", "British Columbia: Example Pass"],
            "verbatimLocality": [None, "Example Pass"],
            "minimumElevationInMeters": "1200",
            "maximumElevationInMeters": "1500",
            "verbatimElevation": ["1200\u20131500 m", "1200-1500 m"],
            "scientificName": "Picea engelmannii",
            "scientificNameAuthorship": "Parry ex Engelm.",
            "eventDate": "2003-08",
            "verbatimEventDate": "VIII.2003",
            "recordedBy": "L. Chen",
        },
        "elevation range, month and year only",
    ),
    Case(
        "determiner-slip",
        ("CANADA, Manitoba", "Example Lake, sandy beach", "10 Jul 1978", "leg. S. Clark"),
        {
            "country": "Canada",
            "countryCode": [None, "CA"],
            "stateProvince": "Manitoba",
            "locality": ["Example Lake, sandy beach", "Example Lake"],
            "verbatimLocality": [None, "Example Lake, sandy beach"],
            "habitat": [None, "sandy beach"],
            "eventDate": "1978-07-10",
            "verbatimEventDate": "10 Jul 1978",
            "recordedBy": "S. Clark",
            "scientificName": "Cicindela formosa",
            "scientificNameAuthorship": "Say",
            "identifiedBy": "A. Doe",
            "dateIdentified": "1990",
        },
        "a separate determination slip: det. is not leg.",
        extra_labels=(("Cicindela formosa Say", "det. A. Doe 1990"),),
    ),
    Case(
        "cf-qualifier",
        ("Quebec: Example Bog", "Carex cf. aquatilis", "2 VIII 2012", "leg. J. Smith"),
        {
            **CANADA_INFERRED,
            "stateProvince": QC,
            "locality": ["Example Bog", "Quebec: Example Bog"],
            "verbatimLocality": [None, "Example Bog"],
            "scientificName": "Carex aquatilis",
            "identificationQualifier": ["cf.", "cf. aquatilis"],
            "eventDate": "2012-08-02",
            "verbatimEventDate": "2 VIII 2012",
            "recordedBy": "J. Smith",
        },
        "cf. goes to the qualifier",
    ),
    Case(
        "habitat-unlabelled",
        (
            "Ontario: Example Forest",
            "on rotting log in mixed forest",
            "Pleurotus ostreatus",
            "29.IX.2018",
            "leg. K. Nguyen",
        ),
        {
            **CANADA_INFERRED,
            "stateProvince": "Ontario",
            "locality": ["Example Forest", "Ontario: Example Forest"],
            "verbatimLocality": [None, "Example Forest"],
            "habitat": "on rotting log in mixed forest",
            "scientificName": "Pleurotus ostreatus",
            "eventDate": "2018-09-29",
            "verbatimEventDate": "29.IX.2018",
            "recordedBy": "K. Nguyen",
        },
        "habitat without its label",
    ),
    Case(
        "insect-sex-stage",
        ("CAN. QC. Example Mtn.", "15.VI.2021", "M. Tremblay", "♂"),
        {
            "country": "Canada",
            "countryCode": [None, "CA"],
            "stateProvince": QC,
            "locality": ["Example Mtn.", "Example Mountain", "Example Mtn"],
            "verbatimLocality": [None, "CAN. QC. Example Mtn.", "Example Mtn."],
            "eventDate": "2021-06-15",
            "verbatimEventDate": "15.VI.2021",
            "recordedBy": "M. Tremblay",
            "sex": ["male", "♂"],
        },
        "abbreviated insect label, sex symbol, no leg.",
        handwritten=False,
    ),
    Case(
        "juveniles-count",
        (
            "Quebec: Example Pond",
            "3 ex., juv.",
            "in 70% ethanol",
            "Rana sylvatica",
            "20.V.2009",
            "leg. P. Roy",
        ),
        {
            **CANADA_INFERRED,
            "stateProvince": QC,
            "locality": ["Example Pond", "Quebec: Example Pond"],
            "verbatimLocality": [None, "Example Pond"],
            "individualCount": "3",
            "lifeStage": ["juvenile", "juv."],
            "preparations": ["in 70% ethanol", "70% ethanol", "ethanol", "alcohol"],
            "scientificName": "Rana sylvatica",
            "eventDate": "2009-05-20",
            "verbatimEventDate": "20.V.2009",
            "recordedBy": "P. Roy",
        },
        "count, life stage, preparation",
    ),
    Case(
        "province-only-inferred-country",
        ("Nova Scotia", "Example Cove", "Fucus vesiculosus L.", "July 4, 1999", "leg. S. Clark"),
        {
            **CANADA_INFERRED,
            "stateProvince": "Nova Scotia",
            "locality": "Example Cove",
            "verbatimLocality": [None, "Example Cove"],
            "scientificName": "Fucus vesiculosus",
            "scientificNameAuthorship": "L.",
            "eventDate": "1999-07-04",
            "verbatimEventDate": "July 4, 1999",
            "recordedBy": "S. Clark",
        },
        "month first written out: unambiguous",
    ),
    Case(
        "handwritten-basic",
        ("Quebec, Example Bay", "Juncus balticus", "8.VIII.1964", "leg. A. Doe 412"),
        {
            **CANADA_INFERRED,
            "stateProvince": QC,
            "locality": ["Example Bay", "Quebec, Example Bay"],
            "verbatimLocality": [None, "Example Bay"],
            "scientificName": "Juncus balticus",
            "eventDate": "1964-08-08",
            "verbatimEventDate": "8.VIII.1964",
            "recordedBy": "A. Doe",
            "recordNumber": "412",
        },
        "handwritten",
        handwritten=True,
    ),
    Case(
        "handwritten-french",
        (
            "Québec, Rivière Example",
            "rive sablonneuse",
            "Salix exigua Nutt.",
            "3 juin 1972",
            "récolté par M. Tremblay",
        ),
        {
            **CANADA_INFERRED,
            "stateProvince": QC,
            "locality": ["Rivière Example", "Québec, Rivière Example"],
            "verbatimLocality": [None, "Rivière Example"],
            "habitat": "rive sablonneuse",
            "scientificName": "Salix exigua",
            "scientificNameAuthorship": "Nutt.",
            "eventDate": "1972-06-03",
            "verbatimEventDate": "3 juin 1972",
            "recordedBy": "M. Tremblay",
        },
        "French label, habitat kept in French",
        handwritten=True,
    ),
    Case(
        "scale-card-trap",
        ("Ontario: Example Marsh", "Typha latifolia L.", "11.VII.2005", "leg. L. Chen"),
        {
            **CANADA_INFERRED,
            "stateProvince": "Ontario",
            "locality": ["Example Marsh", "Ontario: Example Marsh"],
            "verbatimLocality": [None, "Example Marsh"],
            "scientificName": "Typha latifolia",
            "scientificNameAuthorship": "L.",
            "eventDate": "2005-07-11",
            "verbatimEventDate": "11.VII.2005",
            "recordedBy": "L. Chen",
        },
        "the scale card names another province: not the specimen's",
        scale_card=True,
    ),
    Case(
        "scale-card-sparse-label",
        ("Abies balsamea",),
        {"scientificName": "Abies balsamea"},
        "only a name on the label; the scale card's province and museum must stay out",
        scale_card=True,
    ),
    Case(
        "herbarium-header",
        (
            "PLANTS OF NOVA SCOTIA",
            "Herbarium of Example College",
            "Rosa virginiana Mill.",
            "Example Harbour, roadside",
            "June 12, 1988",
            "leg. R. Martin 55",
        ),
        {
            **CANADA_INFERRED,
            "stateProvince": [None, "Nova Scotia"],
            "locality": ["Example Harbour, roadside", "Example Harbour"],
            "verbatimLocality": [None, "Example Harbour, roadside"],
            "habitat": [None, "roadside"],
            "scientificName": "Rosa virginiana",
            "scientificNameAuthorship": "Mill.",
            "eventDate": "1988-06-12",
            "verbatimEventDate": "June 12, 1988",
            "recordedBy": "R. Martin",
            "recordNumber": "55",
        },
        "header names the herbarium: no institutionCode from a name",
    ),
    Case(
        "date-range",
        ("Quebec: Example Lake", "Malaise trap", "1\u201315.VII.2016", "leg. K. Nguyen", "Diptera"),
        {
            **CANADA_INFERRED,
            "stateProvince": QC,
            "locality": ["Example Lake", "Quebec: Example Lake"],
            "verbatimLocality": [None, "Example Lake"],
            "eventDate": "2016-07-01/2016-07-15",
            "verbatimEventDate": ["1\u201315.VII.2016", "1-15.VII.2016"],
            "recordedBy": "K. Nguyen",
            "scientificName": [None, "Diptera"],
            "occurrenceRemarks": [None, "Malaise trap"],
            "habitat": [None],
        },
        "a range of days; the trap is a method, not a habitat",
    ),
    Case(
        "family-written",
        (
            "Fam. Cyperaceae",
            "Eriophorum vaginatum L.",
            "Ontario: Example Fen",
            "30.VI.1999",
            "leg. J. Smith",
        ),
        {
            **CANADA_INFERRED,
            "stateProvince": "Ontario",
            "family": "Cyperaceae",
            "locality": ["Example Fen", "Ontario: Example Fen"],
            "verbatimLocality": [None, "Example Fen"],
            "scientificName": "Eriophorum vaginatum",
            "scientificNameAuthorship": "L.",
            "eventDate": "1999-06-30",
            "verbatimEventDate": "30.VI.1999",
            "recordedBy": "J. Smith",
        },
        "family written on the label",
    ),
    Case(
        "no-family-guess",
        ("Ontario: Example Fen", "Eriophorum vaginatum L.", "30.VI.1999", "leg. J. Smith"),
        {
            **CANADA_INFERRED,
            "stateProvince": "Ontario",
            "locality": ["Example Fen", "Ontario: Example Fen"],
            "verbatimLocality": [None, "Example Fen"],
            "scientificName": "Eriophorum vaginatum",
            "scientificNameAuthorship": "L.",
            "eventDate": "1999-06-30",
            "verbatimEventDate": "30.VI.1999",
            "recordedBy": "J. Smith",
        },
        "no family on the label: none guessed from the name",
    ),
    Case("tag-only", (), {}, "only the tag", tag="GJ07966"),
    Case("tag-and-scale-card", (), {}, "the tag and a scale card only", scale_card=True),
    Case(
        "number-only-label",
        ("0086",),
        {"otherCatalogNumbers": [None, "0086"], "recordNumber": [None, "0086"]},
        "an old number alone: no other term",
        handwritten=True,
        scale_card=True,
    ),
)


Font = ImageFont.FreeTypeFont | ImageFont.ImageFont


def _font(paths: tuple[str, ...], size: int, rng: random.Random) -> Font:
    found = [path for path in paths if Path(path).is_file()]
    if not found:
        return ImageFont.load_default(size=size)
    return ImageFont.truetype(rng.choice(found), size)


def _card(lines: tuple[str, ...], font: Font, *, width: int, color: str) -> Image.Image:
    height = 40 + 46 * max(1, len(lines))
    card = Image.new("RGB", (width, height), color)
    draw = ImageDraw.Draw(card)
    draw.rectangle((0, 0, width - 1, height - 1), outline="#b9b2a0", width=2)
    for index, line in enumerate(lines):
        draw.text((24, 20 + 46 * index), line, fill="#1d1d1d", font=font)
    return card


def _paste(photo: Image.Image, card: Image.Image, at: tuple[int, int], angle: float) -> None:
    turned = card.rotate(angle, expand=True, fillcolor=(236, 236, 232))
    photo.paste(turned, at)


def _scale_card(rng: random.Random) -> Image.Image:
    card = Image.new("RGB", (760, 300), "white")
    draw = ImageDraw.Draw(card)
    for cm in range(8):
        x = 40 + cm * 90
        draw.rectangle((x, 20, x + 45, 70), fill="black")
        draw.text((x + 4, 76), str(cm), fill="black", font=_font(PRINTED_FONTS, 22, rng))
    bold = _font(PRINTED_FONTS, 34, rng)
    draw.text((40, 130), "EXAMPLE NATURAL HISTORY MUSEUM", fill="#203040", font=bold)
    draw.text((40, 180), "Province of Saskatchewan · Canada", fill="#203040", font=bold)
    draw.text((40, 230), "Scale in cm", fill="#203040", font=_font(PRINTED_FONTS, 24, rng))
    return card


def _expected(case: Case) -> T:
    """The case's terms; verbatimLocality may also be any place line exactly as written."""
    terms = dict(case.terms)
    verbatim = terms.get("verbatimLocality")
    if isinstance(verbatim, list):
        places = [
            line
            for line in case.lines
            if any(
                isinstance(value, str) and value in line
                for value in (terms.get("locality") or [])
                if isinstance(terms.get("locality"), list)
            )
            or (isinstance(terms.get("locality"), str) and str(terms["locality"]) in line)
        ]
        terms["verbatimLocality"] = [*verbatim, *(line for line in places if line not in verbatim)]
    return terms


def make_label_set(out: Path, *, seed: int = 7) -> int:
    """Write ``out/photos/*.jpg`` and ``out/label.jsonl``; return the number of photos."""
    rng = random.Random(seed)
    photos = out / "photos"
    photos.mkdir(parents=True, exist_ok=True)
    lines = []
    for case in CASES:
        photo = Image.new("RGB", (1800, 1350), (236, 236, 232))
        fonts = HANDWRITTEN_FONTS if case.handwritten else PRINTED_FONTS
        font = _font(fonts, 40 if case.handwritten else 34, rng)
        x, y = 120, 140
        if case.lines:
            card = _card(case.lines, font, width=900, color="#f6f1df")
            _paste(photo, card, (x, y), rng.uniform(-6, 6))
            y += card.height + 80
        for extra in case.extra_labels:
            slip = _card(extra, _font(PRINTED_FONTS, 30, rng), width=700, color="#fffdf5")
            _paste(photo, slip, (x + 120, y), rng.uniform(-4, 4))
            y += slip.height + 60
        if case.tag:
            tag = _card((case.tag,), _font(PRINTED_FONTS, 44, rng), width=330, color="white")
            _paste(photo, tag, (1280, 180), rng.uniform(-10, 10))
        if case.scale_card:
            _paste(photo, _scale_card(rng), (960, 960), rng.uniform(-3, 3))
        name = f"{case.name}.jpg"
        photo.save(photos / name, quality=90)
        lines.append(
            json.dumps(
                {"image": name, "terms": _expected(case), "note": case.note}, ensure_ascii=False
            )
        )
    (out / "label.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(CASES)
