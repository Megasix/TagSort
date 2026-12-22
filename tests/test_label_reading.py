"""Label transcription through the Reader: never at the tags' expense."""

import json
from dataclasses import dataclass, field
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from PIL import Image

from tagsort import (
    Profile,
    ProviderError,
    ProviderTag,
    Reader,
    StructuredAnswer,
    Usage,
    VisionAnswer,
    VisionRequest,
)
from tagsort.fallback.base import BoxFormat
from tagsort.fallback.label import (
    DEFAULT_PROMPT,
    LABEL_SCHEMA,
    MAX_LABEL_FIELDS,
    OCR_HINT_LINES,
    build_label_instructions,
    check_label_fields,
    ocr_hint_lines,
    parse_label,
)
from tagsort.pipeline.local import LineReading, LocalPipeline, PlainLine
from tests.helpers import DATA
from tests.images import make_image

PROFILE = Profile.from_file(DATA / "museum_a.json")
TAG = ProviderTag("MD04127", "certain", (), (10, 20, 50, 30), 0)
LABEL = {
    "tag": "MD04127",
    "terms": [
        {"term": "recordedBy", "value": "J. Smith", "raw": "leg. J. Smith", "confidence": 0.8}
    ],
    "additional_fields": [],
    "raw_text": "leg. J. Smith",
}
LABEL_JSON = json.dumps(LABEL)


@dataclass
class Provider:
    """Reads tags and answers label requests; ``label`` may be text or an error."""

    label: str | ProviderError = LABEL_JSON
    name: str = "fake"
    model: str = "fake-1"
    max_side: int = 64
    box_format: BoxFormat = "pixels_xyxy"
    asked: list[VisionRequest] = field(default_factory=list)

    def read(self, request: VisionRequest) -> VisionAnswer:
        return VisionAnswer(tags=(TAG,), model="fake-1.2", usage=Usage(100, 10))

    def answer(self, request: VisionRequest) -> StructuredAnswer:
        self.asked.append(request)
        if isinstance(self.label, ProviderError):
            raise self.label
        return StructuredAnswer(text=self.label, model="fake-1.3", usage=Usage(1000, 200))


@dataclass
class TagsOnly:
    """A third-party provider that only reads tags."""

    name: str = "old"
    model: str = "old-1"
    max_side: int = 64
    box_format: BoxFormat = "pixels_xyxy"

    def read(self, request: VisionRequest) -> VisionAnswer:
        return VisionAnswer(tags=(TAG,), model="old-1")


def tags_of(result: Any) -> list[dict[str, Any]]:
    return [tag.to_dict() for tag in result.tags]


def test_without_label_nothing_changes(result_validator: Draft202012Validator) -> None:
    provider = Provider()
    result = Reader(PROFILE, backend=provider).read(make_image(100, 50))
    assert result.label is None
    assert "label" not in result.to_dict()
    assert provider.asked == []
    result_validator.validate(result.to_dict())


def test_label_comes_with_the_same_tags_and_its_bill(
    result_validator: Draft202012Validator,
) -> None:
    provider = Provider()
    reader = Reader(PROFILE, backend=provider)
    plain = reader.read(make_image(100, 50))
    result = reader.read(make_image(100, 50), label=True)
    assert tags_of(result) == tags_of(plain)
    assert result.label is not None
    assert result.label.provider == "fake:fake-1.3"
    assert result.label.prompt == "darwin-core@4"
    assert result.label.tag == "MD04127"
    assert [(v.name, v.value) for v in result.label.terms] == [("recordedBy", "J. Smith")]
    assert result.api_usage is not None
    assert (result.api_usage.calls, result.api_usage.input_tokens) == (2, 1100)
    assert "label" in result.timings_ms
    result_validator.validate(result.to_dict())
    (request,) = provider.asked
    assert request.schema == LABEL_SCHEMA
    assert DEFAULT_PROMPT in request.instructions
    assert max(request.width, request.height) <= provider.max_side
    assert request.jpeg.startswith(b"\xff\xd8")


def test_an_app_prompt_is_used_and_reported_as_custom() -> None:
    provider = Provider()
    result = Reader(PROFILE, backend=provider).read(
        make_image(100, 50), label=True, label_prompt="Read the collector only."
    )
    assert result.label is not None
    assert result.label.prompt == "custom"
    assert "Read the collector only." in provider.asked[0].instructions
    assert DEFAULT_PROMPT not in provider.asked[0].instructions


def test_a_failed_transcription_is_reported_and_the_tags_stay(
    result_validator: Draft202012Validator,
) -> None:
    cases: list[tuple[str | ProviderError, str]] = [
        (ProviderError("blocked", provider="fake", reason="refused"), "refused"),
        ("not json", "invalid_response"),
    ]
    for label, reason in cases:
        result = Reader(PROFILE, backend=Provider(label=label)).read(
            make_image(100, 50), label=True
        )
        assert [tag.text for tag in result.tags] == ["MD04127"]
        assert result.label is not None
        assert result.label.error == reason
        assert not result.label.has_extra_info
        result_validator.validate(result.to_dict())


def test_a_provider_that_only_reads_tags_cannot_transcribe(
    result_validator: Draft202012Validator,
) -> None:
    result = Reader(PROFILE, backend=TagsOnly()).read(make_image(100, 50), label=True)
    assert [tag.text for tag in result.tags] == ["MD04127"]
    assert result.label is not None
    assert (result.label.provider, result.label.error) == ("none", "unavailable")
    result_validator.validate(result.to_dict())


def test_label_only_for_a_photo_whose_tag_is_known(
    result_validator: Draft202012Validator,
) -> None:
    result = Reader(PROFILE, backend=Provider()).read_label(make_image(100, 50))
    assert result.tags == ()
    assert result.label is not None
    assert result.label.has_extra_info
    assert result.api_usage is not None
    assert result.api_usage.calls == 1
    result_validator.validate(result.to_dict())


def test_a_bad_prompt_is_refused_before_anything_is_read() -> None:
    provider = Provider()
    reader = Reader(PROFILE, backend=provider)
    with pytest.raises(ValueError, match="label prompt"):
        reader.read(make_image(100, 50), label=True, label_prompt=" ")
    with pytest.raises(ValueError, match="label prompt"):
        reader.read_label(make_image(100, 50), prompt="x" * 9000)
    assert provider.asked == []


def test_labels_may_have_their_own_provider() -> None:
    tags, labels = Provider(), Provider(name="larger", model="larger-1")
    reader = Reader(PROFILE, backend=TagsOnly(), label_provider=labels)
    result = reader.read(make_image(100, 50), label=True)
    assert [tag.text for tag in result.tags] == ["MD04127"]
    assert result.label is not None
    assert result.label.provider.startswith("larger:")
    assert len(labels.asked) == 1
    assert tags.asked == []
    with pytest.raises(TypeError):
        Reader(PROFILE, backend=TagsOnly(), label_provider=TagsOnly())  # type: ignore[arg-type]


class Lines(LocalPipeline):
    """A local pipeline that reads no tag and fixed plain lines; counts its reads."""

    def __init__(self, *lines: tuple[str, float]) -> None:
        self.model = "stub"
        self.version = "1.0"
        self.lines = lines
        self.reads = 0

    def read(self, image: Image.Image, profile: Profile) -> list[LineReading]:
        return []

    def read_all(
        self, image: Image.Image, profile: Profile
    ) -> tuple[list[LineReading], list[PlainLine]]:
        self.reads += 1
        quad = ((0.0, 0.0), (10.0, 0.0), (10.0, 5.0), (0.0, 5.0))
        return [], [PlainLine(text, confidence, quad, 0.0) for text, confidence in self.lines]


def test_label_requests_carry_the_local_text_recognition_lines_as_hints() -> None:
    labels = Provider()
    local = Lines(("leg. J. Smith", 0.91), ("3", 0.99), ("nmrnnd Roy", 0.14))
    result = Reader(PROFILE, backend=local, label_provider=labels).read_label(make_image(100, 50))
    assert result.label is not None
    assert result.label.error is None
    instructions = labels.asked[0].instructions
    assert "## Text recognition lines (unreliable)" in instructions
    assert "- leg. J. Smith (0.91)" in instructions
    assert "- nmrnnd Roy (0.14)" in instructions
    assert "- 3 (" not in instructions  # a ruler's lone digit
    assert "label_ocr" in result.timings_ms


def test_hints_can_be_turned_off_and_need_a_local_backend() -> None:
    labels = Provider()
    local = Lines(("leg. J. Smith", 0.91))
    reader = Reader(PROFILE, backend=local, label_provider=labels, label_ocr_hints=False)
    reader.read_label(make_image(100, 50))
    assert "Text recognition lines" not in labels.asked[0].instructions
    assert local.reads == 0
    api = Provider()
    Reader(PROFILE, backend=api).read_label(make_image(100, 50))
    assert "Text recognition lines" not in api.asked[0].instructions


def test_an_open_reading_gives_its_lines_without_reading_again() -> None:
    labels = Provider()
    local = Lines(("leg. J. Smith", 0.91))
    reader = Reader(PROFILE, backend=local, label_provider=labels, open_reading=True)
    reader.read(make_image(100, 50), label=True)
    assert local.reads == 1
    assert "- leg. J. Smith (0.91)" in labels.asked[0].instructions


def test_hint_lines_are_cleaned_and_bounded() -> None:
    lines = [("  leg.   A.  B ", 1.4), ("leg. A. B", 0.5), ("12", 0.9)]
    lines += [(f"line {i}", 0.5) for i in range(100)]
    kept = ocr_hint_lines(lines)
    assert kept[0] == ("leg. A. B", 1.0)
    assert len(kept) == OCR_HINT_LINES
    assert build_label_instructions(PROFILE) == build_label_instructions(PROFILE, None, [])


FIELDS = {"hostPlant": "the plant the insect was collected on", "trap": "the trap used"}


def test_app_fields_are_asked_for_and_come_back_first_under_their_keys(
    result_validator: Draft202012Validator,
) -> None:
    answer = dict(
        LABEL,
        additional_fields=[
            {"key": "order", "value": "Diptera", "raw": "Diptera", "confidence": 0.9},
            {"key": "HOSTPLANT", "value": "Salix", "raw": "on Salix", "confidence": 0.4},
            {"key": "hostplant", "value": "Salix alba", "raw": "Salix alba", "confidence": 0.7},
        ],
    )
    provider = Provider(label=json.dumps(answer))
    result = Reader(PROFILE, backend=provider).read(
        make_image(100, 50), label=True, label_fields=FIELDS
    )
    assert result.label is not None
    assert [(v.name, v.value) for v in result.label.additional] == [
        ("hostPlant", "Salix alba"),
        ("order", "Diptera"),
    ]
    result_validator.validate(result.to_dict())
    instructions = provider.asked[0].instructions
    assert "## Fields of this collection" in instructions
    assert "- hostPlant: the plant the insect was collected on" in instructions
    assert instructions.index("## Fields") < instructions.index("## Answer")


def test_app_fields_go_with_an_app_prompt_and_with_label_only_reads() -> None:
    provider = Provider()
    Reader(PROFILE, backend=provider).read_label(
        make_image(100, 50), prompt="Read the collector only.", fields={"trap": "the trap"}
    )
    assert "Read the collector only." in provider.asked[0].instructions
    assert "- trap: the trap" in provider.asked[0].instructions


def test_without_fields_the_instructions_do_not_change() -> None:
    assert build_label_instructions(PROFILE) == build_label_instructions(PROFILE, fields={})
    assert "## Fields" not in build_label_instructions(PROFILE)


def test_app_fields_are_checked_before_anything_is_read() -> None:
    provider = Provider()
    reader = Reader(PROFILE, backend=provider)
    bad: list[tuple[dict[str, str], str]] = [
        ({"1st": "x"}, "must be a letter"),
        ({"host plant": "x"}, "must be a letter"),
        ({"k" * 41: "x"}, "must be a letter"),
        ({"Habitat": "x"}, "Darwin Core term"),
        ({"trap": "x", "TRAP": "y"}, "given twice"),
        ({"trap": "  "}, "no description"),
        ({"trap": "x" * 301}, "longer than 300"),
        ({f"f{i}": "x" for i in range(MAX_LABEL_FIELDS + 1)}, "at most 20"),
    ]
    for fields, message in bad:
        with pytest.raises(ValueError, match=message):
            reader.read(make_image(100, 50), label=True, label_fields=fields)
        with pytest.raises(ValueError, match=message):
            reader.read_label(make_image(100, 50), fields=fields)
    assert provider.asked == []


def test_field_descriptions_are_kept_on_one_line() -> None:
    assert check_label_fields({"trap": " the\n trap  used "}) == (("trap", "the trap used"),)


def test_parsing_without_fields_keeps_free_keys_as_they_are() -> None:
    answer = dict(
        LABEL,
        additional_fields=[{"key": "trap", "value": "Malaise", "raw": "", "confidence": 0.5}],
    )
    reading = parse_label(json.dumps(answer), provider="fake:1", prompt="darwin-core@4")
    assert [(v.name, v.value) for v in reading.additional] == [("trap", "Malaise")]
