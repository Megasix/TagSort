"""Label transcription: instructions, the fixed answer schema and answer parsing."""

import json
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from tagsort import Profile, ProviderError
from tagsort.fallback.label import (
    DEFAULT_PROMPT,
    LABEL_SCHEMA,
    LABEL_TERMS,
    MAX_PROMPT_CHARS,
    build_label_instructions,
    parse_label,
)

PROFILE = Profile.from_dict(
    {
        "schema_version": "1.0",
        "name": "Lot",
        "tags_per_individual": 1,
        "tags": [{"id": "primary", "pattern": "GJ\\d{5}"}],
    }
)


def entry(term: str, value: str, raw: str = "", confidence: float = 0.8) -> dict[str, Any]:
    return {"term": term, "value": value, "raw": raw, "confidence": confidence}


def answer(**fields: Any) -> str:
    return json.dumps(
        {"tag": "GJ07966", "terms": [], "additional_fields": [], "raw_text": "", **fields}
    )


def parse(text: str, prompt: str = "darwin-core@2") -> Any:
    return parse_label(text, provider="fake:fake-1", prompt=prompt)


def test_default_instructions_ask_for_the_tag_with_its_patterns_and_the_darwin_core_terms() -> None:
    text = build_label_instructions(PROFILE)
    assert "- primary: GJ\\d{5}" in text
    assert DEFAULT_PROMPT in text
    assert '"tag"' in text
    assert all(term in text for term in LABEL_TERMS)


def test_an_app_prompt_replaces_the_default_but_never_the_tag_or_the_answer_form() -> None:
    text = build_label_instructions(PROFILE, "  Read only the collector.  ")
    assert "Read only the collector." in text
    assert DEFAULT_PROMPT not in text
    assert "- primary: GJ\\d{5}" in text
    assert '"raw_text"' in text


@pytest.mark.parametrize("prompt", ["", "   ", "x" * (MAX_PROMPT_CHARS + 1)])
def test_empty_or_long_prompts_are_refused(prompt: str) -> None:
    with pytest.raises(ValueError, match="label prompt"):
        build_label_instructions(PROFILE, prompt)


def test_schema_uses_the_subset_every_provider_accepts() -> None:
    Draft202012Validator.check_schema(LABEL_SCHEMA)

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert node["additionalProperties"] is False
                assert set(node["required"]) == set(node["properties"])
            for key in ("minimum", "maximum", "minLength", "maxItems"):
                assert key not in node
            for child in node.values():
                walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)

    walk(LABEL_SCHEMA)
    sample = json.loads(answer(terms=[entry("eventDate", "1987-07-14", "14.VII.1987")]))
    Draft202012Validator(LABEL_SCHEMA).validate(sample)


def test_answer_is_parsed_term_by_term_in_the_terms_order() -> None:
    reading = parse(
        answer(
            terms=[
                entry("eventDate", "1987-07-14", "14.VII.1987", 0.8),
                entry("scientificName", "Carex aquatilis", "Carex aquatilis Wahlenb.", 0.9),
            ],
            additional_fields=[
                {
                    "key": "previousIdentification",
                    "value": "Carex sp.",
                    "raw": "Carex sp.",
                    "confidence": 0.6,
                }
            ],
            raw_text="Carex aquatilis Wahlenb.\n14.VII.1987\n",
        )
    )
    assert reading.provider == "fake:fake-1"
    assert reading.prompt == "darwin-core@2"
    assert reading.tag == "GJ07966"
    assert [(v.name, v.value, v.raw) for v in reading.terms] == [
        ("scientificName", "Carex aquatilis", "Carex aquatilis Wahlenb."),
        ("eventDate", "1987-07-14", "14.VII.1987"),
    ]
    assert [(v.name, v.value) for v in reading.additional] == [
        ("previousIdentification", "Carex sp.")
    ]
    assert reading.raw_text == "Carex aquatilis Wahlenb.\n14.VII.1987"
    assert reading.has_extra_info
    assert reading.to_dict()["terms"][0]["term"] == "scientificName"
    assert reading.to_dict()["additional_fields"][0]["key"] == "previousIdentification"


def test_known_terms_among_other_fields_count_as_terms() -> None:
    reading = parse(
        answer(
            terms=[entry("family", "Ranidae", "Ranidae", 0.9)],
            additional_fields=[
                {"key": "catalogNumber", "value": "AB-001", "raw": "AB-001", "confidence": 0.9},
                {"key": "family", "value": "Hylidae", "raw": "", "confidence": 0.95},
                {"key": "class", "value": "Amphibia", "raw": "Amphibia", "confidence": 0.9},
            ],
        )
    )
    assert [(v.name, v.value) for v in reading.terms] == [
        ("family", "Ranidae"),
        ("catalogNumber", "AB-001"),
    ]
    assert [(v.name, v.value) for v in reading.additional] == [("class", "Amphibia")]


def test_the_tags_own_number_is_never_another_term() -> None:
    reading = parse(
        answer(
            tag="GJ-07966",
            terms=[
                entry("recordNumber", "GJ 07966"),
                entry("catalogNumber", "gj07966"),
                entry("otherCatalogNumbers", "973094"),
                entry("locality", "GJ07966 Pond"),
            ],
        )
    )
    assert [(v.name, v.value) for v in reading.terms] == [
        ("locality", "GJ07966 Pond"),
        ("otherCatalogNumbers", "973094"),
    ]


def test_an_institutions_name_is_not_a_code() -> None:
    reading = parse(
        answer(
            terms=[
                entry("institutionCode", "MUSEUM OF ZOOLOGY", "MUSEUM OF ZOOLOGY"),
                entry("institutionCode", "MZ", "MUSEUM OF ZOOLOGY", 0.9),
                entry("collectionCode", "HERP", "HERP"),
            ]
        )
    )
    assert [(v.name, v.value) for v in reading.terms] == [("collectionCode", "HERP")]


def test_bad_entries_are_dropped_not_the_answer() -> None:
    reading = parse(
        answer(
            terms=[
                entry("notATerm", "x"),
                entry("habitat", "  "),
                {"term": "locality", "value": "Pond 4", "confidence": "high"},
                {"term": "locality", "value": "Pond 4", "raw": 3, "confidence": 1.7},
                entry("recordedBy", "J. Smyth", confidence=0.4),
                entry("recordedBy", "J. Smith", confidence=0.7),
                "nonsense",
            ]
        )
    )
    assert [(v.name, v.value, v.raw, v.confidence) for v in reading.terms] == [
        ("recordedBy", "J. Smith", "", 0.7),
        ("locality", "Pond 4", "", 1.0),
    ]


def test_nothing_besides_the_tag_is_no_extra_info() -> None:
    reading = parse(answer())
    assert not reading.has_extra_info
    assert reading.to_dict()["has_extra_info"] is False


@pytest.mark.parametrize(
    "text",
    ["not json", "[]", json.dumps({"tag": "x"}), answer(terms="none"), answer(tag=None)],
)
def test_answers_off_the_schema_are_invalid(text: str) -> None:
    with pytest.raises(ProviderError) as caught:
        parse(text)
    assert caught.value.reason == "invalid_response"
    assert caught.value.provider == "fake"


def test_default_prompt_fits_as_an_apps_own_prompt() -> None:
    # Apps offer TagSort's prompt as a starting point and send it back as their own.
    from tagsort.fallback.label import DEFAULT_PROMPT

    assert len(DEFAULT_PROMPT) <= MAX_PROMPT_CHARS
