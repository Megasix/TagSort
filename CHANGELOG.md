# Changelog

All notable changes to TagSort. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). Contracts (`schemas/`) are versioned
separately: a breaking change creates a new major version of the schema.

## Unreleased

### Changed

- A local reading one confusable character away from another kind of tag (S/5, O/0, I/1,
  B/8, Z/2, G/6: `FW54019` against `FWS4019`) goes to review with both readings, instead of
  being accepted as the first kind. On lot-03 (small model), 2 of 14 silent errors fewer for
  3 more tags to review; the lot-02 reference set is unchanged (0 silent errors).

### Added

- A decoded barcode or 2D code is made safe before it is matched or returned
  (`safe_code_text`): one line, no controls, zero-width or bidirectional characters, NFC,
  at most 500 characters; binary codes are left out. See `docs/barcodes.md`.
- Label transcription reads the application's own fields besides the Darwin Core terms
  (`Reader.read(..., label_fields=...)`, `Reader.read_label(..., fields=...)`, the server's
  `label_fields`): at most 20 keys, each with a one-line description; their values come
  back first in `additional_fields` under the keys as asked.
- Label transcription sends the lines the local recognizer read on the photo, with their
  confidence, as unreliable hints the provider uses only to confirm what it sees
  (`Reader(..., label_ocr_hints=True)` by default with a local backend). On 45 real
  handwritten labels with Gemini 3.5 Flash: 38 and 39 photos without a mistake instead of
  36 and 37.
- `GeminiProvider(thinking_level=...)` and the server's `TAGSORT_LABEL_THINKING`: with the
  hints, `minimal` read 38 and 40 of the same 45 photos for about a fifth of the output
  tokens.

- Label transcription evaluation: `tagsort-eval label` scores each Darwin Core term
  (correct, wrong, false positive, missed) against a `label.jsonl`, and
  `tagsort-eval label-synth` writes 25 synthetic labels with their answers and traps
  (`docs/label.md`). TagSort's label prompt is now `darwin-core@2`: nothing from scale
  cards, logos or stamps, the year only for an ambiguous day and month, grid coordinates
  never converted, collecting methods out of habitat, locality always filled. On real
  photos with a printed scale card, false positives went from 21 in 80 photos to none.

- Label transcription: `Reader.read(image, label=True)` (server: `label=1`) also
  transcribes the rest of the label into Darwin Core terms with the fallback provider,
  as `ReadResult.label` (`LabelReading`, `LabelValue`); `Reader.read_label` (server:
  `POST /v1/label`) transcribes a photo whose tag is known. TagSort's Darwin Core prompt
  (`darwin-core@2`, `GET /v1/label/prompt`) can be replaced by the application's own
  (`label_prompt`, at most 8,000 characters); the answer always follows TagSort's schema
  and is checked entry by entry. The tags never depend on it: a failure is reported in
  `label.error` (`docs/label.md`). Providers gain `answer()` for raw structured answers
  (`StructuredProvider`, `StructuredAnswer`). Additive to `result.v1.json` and the API.

- Barcodes and 2D codes: `Reader` decodes 1D barcodes, QR, Data Matrix, Aztec and PDF417
  before reading text, with zxing-cpp (Apache 2.0, new `codes` extra, included in both
  Docker images). A code that fits the profile, whole or in part (the end of a URL), is an
  accepted tag with source `barcode` and no OCR; the same text printed under it is not
  returned twice. `Reader(codes=False)` turns it off (`docs/barcodes.md`). Additive to
  `result.v1.json`: `source` may be `"barcode"`.

- `ReadResult.api_usage` (`ApiUsage`): the requests and tokens a vision API billed for
  the image, from the API backend or the fallback, for cost accounting. Optional
  `api_usage` in `result.v1.json`, absent when no vision API was asked.

- NOTICE lists the third-party components of the Docker images: the PP-OCRv6 models
  (Apache 2.0, PaddlePaddle Authors) in both, and NVIDIA's CUDA and cuDNN libraries in the
  GPU image, which stay under NVIDIA's license agreements. Both images now ship LICENSE
  and NOTICE in `/app`.

- Open reading: `Reader(open_reading=True)` (server: `open_reading=1`) also returns
  `other_texts`, the lines that fit no kind of tag, with how likely each is a specimen
  tag and a guess of what it is (`docs/open-reading.md`). Optional in `result.v1.json`.

- Printed headers: a kind of tag in a profile may have a `header`, text printed on that
  kind of tag (`ENTOMOLOGY COLLECTION`). When a reading fits several kinds, the kind
  whose header is seen in the photo is reported (`docs/headers.md`). Optional in
  `profile.v1.json`; profiles without it are unchanged.

- `LocalPipeline(device=..., threads=...)`: read on an NVIDIA GPU with `device="cuda"`, or
  `device="auto"` to use one when available; `threads` sets the CPU threads per photo.
- Server settings `TAGSORT_DEVICE` and `TAGSORT_THREADS`.
- `GET /ping`, a load-balancer probe (200 once the model is loaded, 503 otherwise), and a
  guide to deploying the GPU image on Runpod Serverless.
- `docker/Dockerfile.gpu`: the server on a GPU (`onnxruntime-gpu`, CUDA 13), published as
  `ghcr.io/megasix/tagsort:<version>-gpu`.

### Changed

- A space where a pattern allows none no longer counts against a reading: written or
  printed tags often have a gap (`GJ 07966`). The local decoder reads such a space as a
  separator, and vision API answers that fit only without their spaces are kept without
  them, so the tag comes out as `GJ07966` with the confidence of a tag without the gap.
  Spaces a pattern contains are still required (`docs/patterns.md`).

- A profile may list no kinds of tag (`"tags": []` in `profile.v1.json`, which no longer
  sets `minItems`). Nothing is read as a tag, and open reading returns every line in
  `other_texts`, so a collection can be read before its tags are described. Profiles
  valid before stay valid; the vision API prompt leaves out the patterns when there are
  none.

- GPU image: NVIDIA development headers are removed, except those the CUDA agreement lists
  as distributable, and the image's license label reads
  `Apache-2.0 AND LicenseRef-NVIDIA-Proprietary`.

- On a GPU, ONNX Runtime's CUDA provider picks cuDNN convolution algorithms heuristically
  instead of benchmarking them again for every new text-line width.

- ONNX Runtime threads and the server's default concurrency now follow the CPUs the
  process may really use (affinity and container CPU quota) instead of the host's cores.

## [0.1.0] - 2026-10-06

First public release.

### Added

- **Local reading** with PP-OCRv6 detection and recognition models (tiny 6 MB, small 31 MB,
  medium 139 MB; Apache 2.0, official ONNX releases), downloaded only on request and checked
  against SHA-256 manifests: `tagsort models download`.
- **Profiles** (`profile.v1.json`) with a regex subset compiled to a minimal automaton;
  invalid patterns are rejected with stable error codes and positions.
- **Grammar-constrained decoding**: recognition only returns texts the profile accepts.
- **Results** (`result.v1.json`) with text, confidence, status (`accepted`, `review`,
  `unreadable`), polygon, angle, candidates and source. A reading is accepted only when it
  fits the profile; tags that read differently upside down always go to review.
- **Vision API providers**: Gemini (recommended default), Anthropic, OpenAI and DeepSeek,
  as a whole-photo backend or as a fallback that receives only the crop of doubtful tags.
- `Reader.read_batch(workers=...)`: parallel reading in input order with constant memory.
- **Command line**: `tagsort read` (one JSON line per photo), `tagsort serve`,
  `tagsort models`.
- **HTTP server** (`server` extra, Starlette) implementing `api.v1.openapi.json`, and a
  **Docker image** with the tiny and small models.
- **Evaluation**: `tagsort-eval run`, `compare` and `prelabel` (AI pre-labeling with a
  plain review page), with reports in `eval/reports/`.
- **Reference vectors** for porting the pattern grammar and the local pipeline to other
  languages.

### Measured

On the reference set (160 photos, 60 printed tags): zero silent errors in every
configuration; `ppocrv6-medium` read 60 of 60 locally, `ppocrv6-tiny` 58 of 60 at 283
photos per minute on a laptop, Gemini Flash-Lite 60 of 60 for about 0.51 USD per 1,000
photos. Confidence scores are provisional until calibration on more labeled data.

[0.1.0]: https://github.com/Megasix/TagSort/releases/tag/v0.1.0
