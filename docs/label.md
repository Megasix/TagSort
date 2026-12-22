# Label transcription

Besides its tags, a specimen photo often shows the rest of the label: taxon, collector,
date, place, coordinates, notes. With a vision API provider, TagSort can transcribe it into
[Darwin Core](https://dwc.tdwg.org/terms/) terms, for the calling application to offer as
suggestions. It is off by default and asked per request.

```python
from tagsort import GeminiProvider, Profile, Reader

reader = Reader(Profile.from_file("museum_a.json"), fallback=GeminiProvider(api_key="..."))
result = reader.read("IMG_0412.jpg", label=True)
for value in result.label.terms:
    print(value.name, value.value, value.raw, value.confidence)
```

On the server: `label=1` on `POST /v1/read`, or `POST /v1/label` for a photo whose tag is
known already (no tags read). The provider is the server's fallback (`TAGSORT_FALLBACK`).

## What never changes

- **The tags.** They come from the pipeline as without transcription (local models, then
  the fallback on doubtful crops). Transcription is a separate request; if it fails,
  `label` says why (`error.reason`: `invalid_response`, `refused`, `truncated`,
  `unavailable` when no provider can do it…) and the tags are returned as usual.
- **The answer's shape.** The provider must answer with TagSort's JSON Schema
  (`LABEL_SCHEMA`, through each provider's structured output), whatever the prompt. Each
  entry is then checked: an unknown term, an empty value or a confidence that is not a
  number drops that entry only. For a term given twice, the more confident entry is kept.
- **Nothing is decided here.** The values are suggestions; the application shows them to a
  person, who accepts or dismisses each one.

## The prompt

The instructions have five parts:

1. TagSort's opening: what the photo is, and the tag to report in `tag`, with the profile's
   patterns. The application compares it with the tags read.
2. The label prompt: TagSort's Darwin Core prompt (`darwin-core@4`, `GET /v1/label/prompt`),
   or the application's own (`label_prompt`, at most 8,000 characters), reported as
   `custom`.
3. The application's own fields, if it asks for any (below).
4. With a local backend, the lines its text recognizer read on the photo, each with its
   confidence, as unreliable hints (below). `Reader(..., label_ocr_hints=False)` leaves
   them out.
5. TagSort's closing: the terms allowed and the answer's form.

TagSort's prompt asks for normalized values (ISO 8601 dates, decimal degrees, meters, full
English country names with their ISO code) with the text as written in `raw`, and the
verbatim terms (`verbatimEventDate`, `verbatimCoordinates`, `verbatimElevation`). It never
asks to correct a scientific name: the application checks names against a taxonomic
backbone.

## The result

```json
"label": {
  "provider": "gemini:gemini-3.5-flash-lite",
  "prompt": "darwin-core@4",
  "tag": "MD04127",
  "terms": [
    { "term": "scientificName", "value": "Carex aquatilis", "raw": "Carex aquatilis Wahlenb.", "confidence": 0.9 },
    { "term": "eventDate", "value": "1987-07-14", "raw": "14.VII.1987", "confidence": 0.8 }
  ],
  "additional_fields": [
    { "key": "previousIdentification", "value": "Carex sp.", "raw": "Carex sp. det. B. Roe", "confidence": 0.6 }
  ],
  "raw_text": "Example Herbarium\nCarex aquatilis Wahlenb.\n14.VII.1987",
  "has_extra_info": true
}
```

`api_usage` counts the transcription with the other requests, and `timings_ms.label` its
time.

### The application's own fields

A collection often records what no Darwin Core term holds: a host plant, a trap, a drawer
or an internal code. The application names these fields, each with a one-line description
of what to read, and TagSort asks the provider for them besides the terms:

```python
reader.read_label(photo, fields={"hostPlant": "the plant the insect was collected on"})
```

Over HTTP, `label_fields` is a JSON list:
`[{"key": "hostPlant", "description": "the plant the insect was collected on"}]`.

- At most 20 fields. A key is a letter then letters, digits or underscores (at most 40),
  unique whatever its case, and never a Darwin Core term (those are read as terms
  anyway). A description is one line of at most 300 characters.
- The values come back in `additional_fields` under the keys as asked, first, one per
  field (the most confident when the provider gives two), with the same `value`, `raw`
  and `confidence`. Other free keys follow as before.
- The answer's schema does not change, and the fields work with TagSort's prompt or the
  application's own. Each field adds a few output tokens when the label shows it.

### Text recognition hints

The local recognizer reads printed lines well and handwriting badly, often with a high
confidence on a wrong reading ("Rana clamitaus" at 0.85), and it may miss a label entirely.
So the provider always gets the photo; the lines, at most 60 with at least three letters
or digits each, only help it confirm a word it is unsure of, and never override what it
sees. A photo read with `open_reading` reuses its lines; otherwise the label request reads
them once more (`timings_ms.label_ocr`).

Measured on the 45 real photos below (2026-12-09, Gemini 3.5 Flash, two runs each; one
collection, mostly handwritten labels: other collections may differ):

| | Photo only | Photo and hints | Hints only, no photo |
| --- | --- | --- | --- |
| Default thinking, photos without a mistake | 36, 37 of 45 | 38, 39 of 45 | 16 of 45 |
| Minimal thinking, photos without a mistake | 37, 31 of 45 | 38, 40 of 45 | |
| Output tokens a photo, default / minimal | about 2,250 / 460 | about 2,200 / 450 | |

The hints add about 220 input tokens. With them, minimal thinking was as accurate as the
default and steadier than minimal thinking without them, for about a fifth of the output
tokens, which make most of the bill. Sending the hints without the photo saved little
(output tokens stayed the same) and copied the recognizer's mistakes.
`GeminiProvider(thinking_level="minimal")`, or `TAGSORT_LABEL_THINKING=minimal` on the
server, asks for it.

## Cost and privacy

The whole photo, re-encoded as JPEG without metadata and at most the provider's
`max_side` (2,048 pixels for Gemini), goes to the provider: about 1,500 to 3,000 tokens a
photo with Gemini Flash-Lite, a fraction of a US cent (see [costs.md](costs.md) for prices).
The fallback alone only ever sends crops of doubtful tags: applications must tell their
users before turning transcription on.

## Measuring it

`tagsort-eval label DATASET --provider gemini [--prompt FILE]` scores the terms against a
`label.jsonl` (one line per photo, the terms its label supports; any other term returned
is a false positive). `tagsort-eval label-synth OUT` writes 25 synthetic labels, each with
one difficulty: Roman numeral months, an ambiguous day and month, degrees and minutes, UTM,
feet, collector against determiner, a collector's number, "cf.", sex and life stage, and
scale cards printed with a museum's name and a province, which must give no term.

Version 4 says version 3 in 6,400 characters instead of 8,000, so an application can add
its own lines within the limit, and treats an abbreviation of a heading ("MZ" for "MUSEUM OF
ZOOLOGY") like the heading. On the real labels below, Flash-Lite made 30 to 34 of 45 photos
without a mistake over three runs, and Flash 38; synthetic labels 23 of 25, scale-card
photos 80 of 80.

**Which model.** Labels are read by the fallback provider unless the reader is given its
own (`Reader(..., label_provider=...)`, or `TAGSORT_LABEL_FALLBACK` on the server). On the
real labels below, Gemini 3.5 Flash with its default thinking was the most accurate and
the most stable (38 of 45 photos without a mistake on every run), at about 3 US cents per
photo against 0.2 for Flash-Lite, whose results vary from run to run (22 to 34). Flash
with minimal thinking sat between them (33 to 38, about 0.9 cent).

TagSort's prompt version 3 (2026-12-08), measured on 45 real photos of a herpetology
collection (34 labels, mostly handwritten in the 1960s and 1970s, and 11 photos of a tag
and printed cards only), on the synthetic set and on 80 photos of tags with a scale card:

| | Flash-Lite, v2 | Flash-Lite, v3 | Flash, v2 | Flash, v3 |
| --- | --- | --- | --- | --- |
| Real labels without a mistake | 18 of 45 | 34 of 45 | 29 of 45 | 38 of 45 |
| False positives / wrong / missed, real labels | 3 / 31 / 6 | 1 / 14 / 2 | 4 / 11 / 8 | 2 / 6 / 0 |
| Synthetic labels without a mistake | 25 of 25 | 24 of 25 | | 25 of 25 |
| Tags and a scale card only, without a mistake | 80 of 80 | 80 of 80 | | 80 of 80 |
| Output tokens per photo (thinking included) | 450 | 430 | 1,920 | 2,040 |

Version 2 put a heading such as "MUSEUM OF ZOOLOGY" printed on the label in
`institutionCode`, wrote counties as "Essex Co." or "Essex County", left `locality` empty
when the place was a town, and wrote "F.W. + A.K. Smith" as one person. Version 3 fixes
these; the answer parser also moves a known term found in `additional_fields` to the terms
and drops a `recordNumber` or catalogue number equal to the tag. What remains is reading
hard handwriting: Flash misreads less than Flash-Lite, and neither invents a town any more,
but both still misread a few cursive place names and collectors.

Version 2 against version 1 (synthetic set and scale cards): version 1 took the museum's
name on a scale card for `institutionCode` on a quarter of the real photos, read 03/04/1987
as 4 March, converted UTM coordinates badly, and put a Malaise trap in `habitat`. Reports:
`eval/reports/label-*`. Measure on photos of your own labels: handwriting varies more than
any prompt.
