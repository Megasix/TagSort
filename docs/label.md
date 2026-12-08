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

The instructions have three parts:

1. TagSort's opening: what the photo is, and the tag to report in `tag`, with the profile's
   patterns. The application compares it with the tags read.
2. The label prompt: TagSort's Darwin Core prompt (`darwin-core@1`, `GET /v1/label/prompt`),
   or the application's own (`label_prompt`, at most 8,000 characters), reported as
   `custom`.
3. TagSort's closing: the terms allowed and the answer's form.

TagSort's prompt asks for normalized values (ISO 8601 dates, decimal degrees, meters, full
English country names with their ISO code) with the text as written in `raw`, and the
verbatim terms (`verbatimEventDate`, `verbatimCoordinates`, `verbatimElevation`). It never
asks to correct a scientific name: the application checks names against a taxonomic
backbone.

## The result

```json
"label": {
  "provider": "gemini:gemini-3.5-flash-lite",
  "prompt": "darwin-core@1",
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

## Cost and privacy

The whole photo, re-encoded as JPEG without metadata and at most the provider's
`max_side` (2,048 pixels for Gemini), goes to the provider: about 1,500 to 3,000 tokens a
photo with Gemini Flash-Lite, a fraction of a US cent (see [costs.md](costs.md) for prices).
The fallback alone only ever sends crops of doubtful tags: applications must tell their
users before turning transcription on.
