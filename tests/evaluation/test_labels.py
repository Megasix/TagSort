"""Label transcription evaluation: value matching, scoring, caching and the report."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from tagsort import Profile, StructuredAnswer, TagSortError, Usage, VisionAnswer, VisionRequest
from tagsort.evaluation.cli import main
from tagsort.evaluation.label_synth import CASES, make_label_set
from tagsort.evaluation.labels import (
    LabelCase,
    load_label_dataset,
    render_label_report,
    run_label_dataset,
    same_value,
    score_label,
)
from tagsort.fallback.base import BoxFormat
from tagsort.fallback.label import LABEL_TERMS
from tagsort.pipeline.reader import Reader
from tests.images import make_image

PROFILE = Profile.from_dict(
    {"schema_version": "1.0", "name": "t", "tags_per_individual": 1, "tags": []}
)


@pytest.mark.parametrize(
    ("term", "expected", "got", "same"),
    [
        ("decimalLatitude", "46.8139", "46.81389", True),
        ("decimalLongitude", "-71.2083", "71.2083", False),
        ("minimumElevationInMeters", "381", "382", True),
        ("minimumElevationInMeters", "381", "390", False),
        ("individualCount", "3", "3.0", True),
        ("recordedBy", "J. Smith | A. Doe", "A. Doe & J. Smith", True),
        ("recordedBy", "J. Smith", "J. Smyth", False),
        ("countryCode", "CA", "ca", True),
        ("locality", "Example Pond", "example pond.", True),
        ("locality", "7 mi. S. Example, Hwy. 35", "7 mi S Example, Hwy 35", True),
        ("locality", "Example Ck at Sample Rd.", "Example Ckt. Country Rd., 6.4 miles", False),
        ("recordedBy", "R. King | P. King", "R. + P. King", False),
        ("recordedBy", "A. Doe | J. Smith", "A. Doe + J. Smith", True),
        ("eventDate", "1987-07-14", "1987-07-14", True),
        ("eventDate", "1987-07-14", "1987-14-07", False),
        ("decimalLatitude", "46.8", "north", False),
    ],
)
def test_values_are_compared_as_their_term_needs(
    term: str, expected: str, got: str, same: bool
) -> None:
    assert same_value(term, expected, got) is same


def test_scoring_counts_each_kind_of_mistake() -> None:
    case = LabelCase(
        image=Path("a.jpg"),
        expected={
            "recordedBy": ["J. Smith"],
            "eventDate": ["1987-07-14"],
            "habitat": ["wet meadow"],
            "country": [None, "Canada"],
        },
    )
    result = score_label(
        case,
        {
            "recordedBy": "J. Smith",
            "eventDate": "1987-04-07",
            "stateProvince": "Saskatchewan",
            "catalogNumber": "GJ07123",
        },
    )
    kinds = {
        term: next(
            name
            for name in ("correct", "wrong", "false_positive", "missed")
            if getattr(score, name)
        )
        for term, score in result.scores.items()
        if score.returned or score.missed
    }
    assert kinds == {
        "recordedBy": "correct",
        "eventDate": "wrong",
        "stateProvince": "false_positive",
        "habitat": "missed",
    }
    # Leaving out a term whose answer may be absent is fine; the tag's number is not scored.
    assert "country" not in kinds
    assert "catalogNumber" not in result.scores
    assert len(result.problems) == 3


def test_dataset_lines_are_checked(tmp_path: Path) -> None:
    (tmp_path / "photos").mkdir()
    make_image(20, 20).save(tmp_path / "photos" / "a.jpg")
    (tmp_path / "label.jsonl").write_text(
        json.dumps({"image": "a.jpg", "terms": {"habitat": "bog", "country": [None, "Canada"]}})
        + "\n",
        encoding="utf-8",
    )
    (case,) = load_label_dataset(tmp_path)
    assert case.expected == {"habitat": ["bog"], "country": [None, "Canada"]}
    for line, message in [
        ({"image": "a.jpg", "terms": {"colour": "red"}}, "unknown term"),
        ({"image": "b.jpg", "terms": {}}, "not found"),
        ({"terms": {}}, "image"),
    ]:
        (tmp_path / "label.jsonl").write_text(json.dumps(line) + "\n", encoding="utf-8")
        with pytest.raises(TagSortError, match=message):
            load_label_dataset(tmp_path)


@dataclass
class Provider:
    name: str = "fake"
    model: str = "fake-1"
    max_side: int = 64
    box_format: BoxFormat = "pixels_xyxy"
    asked: list[str] = field(default_factory=list)

    def read(self, request: VisionRequest) -> VisionAnswer:
        return VisionAnswer(tags=(), model="fake-1")

    def answer(self, request: VisionRequest) -> StructuredAnswer:
        self.asked.append(request.instructions)
        terms = [{"term": "habitat", "value": "bog", "raw": "Hab. bog", "confidence": 0.9}]
        body = {"tag": "", "terms": terms, "additional_fields": [], "raw_text": "Hab. bog"}
        return StructuredAnswer(text=json.dumps(body), model="fake-1", usage=Usage(100, 10))


def test_answers_are_cached_per_prompt_and_reported(tmp_path: Path) -> None:
    (tmp_path / "photos").mkdir()
    make_image(30, 30).save(tmp_path / "photos" / "a.jpg")
    cases = [LabelCase(image=tmp_path / "photos" / "a.jpg", expected={"habitat": ["bog"]})]
    provider = Provider()
    reader = Reader(PROFILE, backend=provider)
    cache = tmp_path / "cache"
    for _ in range(2):
        results = run_label_dataset(cases, reader=reader, prompt=None, cache=cache)
    run_label_dataset(cases, reader=reader, prompt="Read the habitat.", cache=cache)
    assert len(provider.asked) == 2
    markdown, data = render_label_report(
        results, name="set", provider="fake:fake-1", prompt_name="darwin-core@2"
    )
    assert data["clean"] == 1
    assert data["total"]["correct"] == 1
    assert data["tokens"] == {"input": 100, "output": 10}
    assert "| habitat | 1 | 0 | 0 | 0 | 100.0 % | 100.0 % |" in markdown


def test_synthetic_set_holds_known_terms_and_traps(tmp_path: Path) -> None:
    assert main(["label-synth", str(tmp_path)]) == 0
    cases = load_label_dataset(tmp_path)
    assert len(cases) == len(CASES) == make_label_set(tmp_path / "again")
    assert all(term in LABEL_TERMS for case in cases for term in case.expected)
    traps = [case for case in cases if case.image.stem.startswith(("tag-", "scale-card-sparse"))]
    assert traps
    assert all("country" not in case.expected for case in traps)
