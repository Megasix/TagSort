"""HTTP server: every response is checked against schemas/api.v1.openapi.json."""

import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import pytest
from jsonschema import Draft202012Validator
from PIL import Image
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012
from starlette.testclient import TestClient

from tagsort import (
    ModelError,
    Profile,
    ProviderTag,
    StructuredAnswer,
    TagSortError,
    Usage,
    VisionAnswer,
    VisionRequest,
)
from tagsort.fallback.base import BoxFormat
from tagsort.pipeline.local import LineReading, LocalPipeline, PlainLine
from tagsort.server import ServerConfig, create_app
from tests.helpers import load_schema

API = load_schema("api.v1.openapi.json")
REGISTRY = Registry().with_resources(
    [
        ("result.v1.json", Resource.from_contents(load_schema("result.v1.json"))),
        ("api.v1.openapi.json", Resource.from_contents(API, default_specification=DRAFT202012)),
    ]
)
PROFILE = {
    "schema_version": "1.0",
    "name": "Lot",
    "tags_per_individual": 1,
    "tags": [{"id": "primary", "pattern": "GJ\\d{5}"}],
}
TOKEN = "s3cret"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def check(schema: dict[str, Any], body: Any) -> None:
    Draft202012Validator(schema, registry=REGISTRY).validate(body)


def component(name: str) -> dict[str, Any]:
    return {"$ref": f"api.v1.openapi.json#/components/schemas/{name}"}


class StubPipeline(LocalPipeline):
    def __init__(
        self, model: str = "stub", *, device: str = "cpu", threads: int | None = None
    ) -> None:
        self.model = model
        self.version = "1.0"
        self.device = device
        self.threads = threads

    def read(self, image: Image.Image, profile: Profile) -> list[LineReading]:
        return [
            LineReading(
                quad=((10.0, 10.0), (90.0, 10.0), (90.0, 30.0), (10.0, 30.0)),
                angle=0.0,
                readings=(("GJ07966", 0.97, "primary"),),
                agrees=True,
                crop=Image.new("RGB", (80, 20), "white"),
            )
        ]

    def read_all(
        self, image: Image.Image, profile: Profile
    ) -> tuple[list[LineReading], list[PlainLine]]:
        quad = ((10.0, 40.0), (90.0, 40.0), (90.0, 60.0), (10.0, 60.0))
        return self.read(image, profile), [
            PlainLine(text="ENTOMOLOGY", confidence=0.8, quad=quad, angle=0.0),
            PlainLine(text="15950-1", confidence=0.9, quad=quad, angle=0.0),
        ]


@dataclass
class StubFallback:
    name: str = "fake"
    model: str = "fake-1"
    max_side: int = 256
    box_format: BoxFormat = "pixels_xyxy"
    closed: bool = False

    def read(self, request: VisionRequest) -> VisionAnswer:
        tag = ProviderTag("GJ07966", "certain", (), (1, 1, 10, 10), 0)
        return VisionAnswer(tags=(tag,), model="fake-1", usage=Usage())

    def close(self) -> None:
        self.closed = True


def png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (120, 60), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def client(config: ServerConfig | None = None, **factories: Any) -> TestClient:
    app = create_app(
        config or ServerConfig(token=TOKEN, profiles={"lot": Profile.from_dict(PROFILE)}),
        pipeline_factory=factories.get("pipeline", StubPipeline),
        fallback_factory=factories.get("fallback"),
    )
    return TestClient(app, raise_server_exceptions=factories.get("raise_errors", True))


def test_contract_is_valid_openapi_with_json_schemas() -> None:
    assert API["openapi"] == "3.1.0"
    for name, schema in API["components"]["schemas"].items():
        Draft202012Validator.check_schema(schema), name


def test_health_needs_no_token() -> None:
    with client() as c:
        response = c.get("/v1/health")
    assert response.status_code == 200
    check(component("Health"), response.json())
    assert response.json()["fallback"] is None


def test_models_lists_known_models() -> None:
    with client() as c:
        response = c.get("/v1/models", headers=AUTH)
    assert response.status_code == 200
    check(component("Models"), response.json())
    assert [m["name"] for m in response.json()["models"]] == [
        "ppocrv6-tiny",
        "ppocrv6-small",
        "ppocrv6-medium",
    ]


def test_read_with_a_profile_document() -> None:
    with client() as c:
        response = c.post(
            "/v1/read",
            headers=AUTH,
            files={"image": ("p.png", png())},
            data={"profile": json.dumps(PROFILE)},
        )
    assert response.status_code == 200
    body = response.json()
    check({"$ref": "result.v1.json"}, body)
    assert [(t["text"], t["status"]) for t in body["tags"]] == [("GJ07966", "accepted")]


def test_read_with_a_profile_name() -> None:
    with client() as c:
        response = c.post(
            "/v1/read",
            headers=AUTH,
            files={"image": ("p.png", png())},
            data={"profile_name": "lot"},
        )
    assert response.status_code == 200


def test_fallback_is_reported_and_closed() -> None:
    made: list[StubFallback] = []

    def factory(spec: str) -> StubFallback:
        made.append(StubFallback())
        return made[-1]

    config = ServerConfig(token=TOKEN, fallback="fake")
    with client(config, fallback=factory) as c:
        assert c.get("/v1/health").json()["fallback"] == "fake:fake-1"
    assert made[0].closed


@pytest.mark.parametrize(
    ("headers", "files", "data", "status", "code"),
    [
        ({}, {"image": ("p.png", b"x")}, {"profile_name": "lot"}, 401, "unauthorized"),
        (
            {"Authorization": "Bearer nope"},
            {"image": ("p.png", b"x")},
            {"profile_name": "lot"},
            401,
            "unauthorized",
        ),
        (AUTH, {}, {"profile_name": "lot"}, 400, "invalid_request"),
        (AUTH, {"image": ("p.png", b"x")}, {}, 400, "invalid_request"),
        (AUTH, {"image": ("p.png", b"x")}, {"profile_name": "other"}, 404, "unknown_profile"),
        (AUTH, {"image": ("p.png", b"x")}, {"profile": "{"}, 400, "invalid_profile"),
        (
            AUTH,
            {"image": ("p.png", b"not an image")},
            {"profile_name": "lot"},
            400,
            "invalid_image",
        ),
    ],
)
def test_errors(headers: dict[str, str], files: Any, data: Any, status: int, code: str) -> None:
    with client() as c:
        response = c.post("/v1/read", headers=headers, files=files, data=data)
    assert response.status_code == status
    check(component("Error"), response.json())
    assert response.json()["error"]["code"] == code


def test_invalid_pattern_says_where_and_why() -> None:
    bad = {**PROFILE, "tags": [{"id": "primary", "pattern": "GJ\\d+"}]}
    with client() as c:
        response = c.post(
            "/v1/read",
            headers=AUTH,
            files={"image": ("p.png", png())},
            data={"profile": json.dumps(bad)},
        )
    error = response.json()["error"]
    check(component("Error"), response.json())
    assert (response.status_code, error["code"], error["pattern_code"], error["location"]) == (
        400,
        "invalid_pattern",
        "unbounded_quantifier",
        "tags[0].pattern",
    )


def test_not_multipart() -> None:
    with client() as c:
        response = c.post(
            "/v1/read",
            headers={**AUTH, "content-type": "multipart/form-data; boundary=x"},
            content=b"garbage",
        )
    assert response.json()["error"]["code"] in {"invalid_request"}


def test_large_uploads_are_refused() -> None:
    config = ServerConfig(
        token=TOKEN, profiles={"lot": Profile.from_dict(PROFILE)}, max_upload_bytes=1000
    )
    with client(config) as c:
        response = c.post(
            "/v1/read",
            headers=AUTH,
            files={"image": ("p.bin", b"x" * 5000)},
            data={"profile_name": "lot"},
        )
    assert (response.status_code, response.json()["error"]["code"]) == (413, "too_large")


def test_missing_model_answers_503() -> None:
    def broken(model: str, **options: Any) -> LocalPipeline:
        raise ModelError("model 'x' is not downloaded")

    with client(pipeline=broken) as c:
        response = c.post(
            "/v1/read",
            headers=AUTH,
            files={"image": ("p.png", png())},
            data={"profile_name": "lot"},
        )
        assert c.get("/v1/health").status_code == 200
        ping = c.get("/ping")
    assert (response.status_code, response.json()["error"]["code"]) == (503, "model_unavailable")
    assert (ping.status_code, ping.json()["error"]["code"]) == (503, "model_unavailable")


def test_unexpected_errors_are_hidden() -> None:
    class Exploding(StubPipeline):
        def read(self, image: Image.Image, profile: Profile) -> list[LineReading]:
            raise RuntimeError("secret detail")

    with client(pipeline=Exploding, raise_errors=False) as c:
        response = c.post(
            "/v1/read",
            headers=AUTH,
            files={"image": ("p.png", png())},
            data={"profile_name": "lot"},
        )
    assert response.status_code == 500
    assert response.json() == {"error": {"code": "internal", "message": "internal error"}}


def test_config_from_env(tmp_path: Path) -> None:
    (tmp_path / "museum_a.json").write_text(json.dumps(PROFILE))
    config = ServerConfig.from_env(
        {
            "TAGSORT_API_TOKEN": "t",
            "TAGSORT_PROFILES": str(tmp_path),
            "TAGSORT_MODEL": "ppocrv6-tiny",
            "TAGSORT_FALLBACK": "gemini",
            "TAGSORT_MAX_UPLOAD_MB": "2",
            "TAGSORT_CONCURRENCY": "3",
        }
    )
    assert (config.token, config.model, config.fallback, config.concurrency) == (
        "t",
        "ppocrv6-tiny",
        "gemini",
        3,
    )
    assert config.max_upload_bytes == 2 * 1024 * 1024
    assert list(config.profiles) == ["museum_a"]
    defaults = ServerConfig.from_env({"TAGSORT_ALLOW_NO_TOKEN": "1"})
    assert (defaults.token, defaults.model, defaults.fallback) == (None, "ppocrv6-small", None)
    with pytest.raises(TagSortError, match="TAGSORT_API_TOKEN"):
        ServerConfig.from_env({})


def test_no_token_mode_for_local_development() -> None:
    config = ServerConfig(token=None, profiles={"lot": Profile.from_dict(PROFILE)})
    with client(config) as c:
        assert c.get("/v1/models").status_code == 200


def test_default_fallback_needs_its_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from tagsort.server import _default_fallback

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(TagSortError, match="GEMINI_API_KEY is not set"):
        _default_fallback("gemini")
    with pytest.raises(TagSortError, match="unknown fallback provider"):
        _default_fallback("nope")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    provider = _default_fallback("gemini:gemini-3.5-flash-lite")
    assert provider.model == "gemini-3.5-flash-lite"


def test_device_and_threads_come_from_the_environment() -> None:
    config = ServerConfig.from_env(
        {"TAGSORT_API_TOKEN": TOKEN, "TAGSORT_DEVICE": "auto", "TAGSORT_THREADS": "3"}
    )
    assert (config.device, config.threads) == ("auto", 3)
    assert ServerConfig.from_env({"TAGSORT_API_TOKEN": TOKEN}).device == "cpu"
    with pytest.raises(TagSortError, match="TAGSORT_DEVICE"):
        ServerConfig.from_env({"TAGSORT_API_TOKEN": TOKEN, "TAGSORT_DEVICE": "tpu"})
    for bad in ("0", "-1", "two"):
        with pytest.raises(TagSortError, match="TAGSORT_THREADS"):
            ServerConfig.from_env({"TAGSORT_API_TOKEN": TOKEN, "TAGSORT_THREADS": bad})


def test_the_pipeline_gets_the_device_and_threads() -> None:
    built: list[StubPipeline] = []

    def factory(model: str, **options: Any) -> StubPipeline:
        built.append(StubPipeline(model, **options))
        return built[-1]

    config = ServerConfig(token=TOKEN, device="cuda", threads=2)
    with client(config, pipeline=factory) as c:
        assert c.get("/v1/health").status_code == 200
    assert (built[0].device, built[0].threads) == ("cuda", 2)


def test_ping_answers_once_the_model_is_loaded() -> None:
    with client() as c:
        response = c.get("/ping")
    assert (response.status_code, response.json()) == (200, {"status": "ok"})


def test_open_reading_adds_the_other_lines_most_likely_tags_first() -> None:
    with client() as c:
        plain = c.post(
            "/v1/read",
            headers=AUTH,
            files={"image": ("p.png", png())},
            data={"profile_name": "lot"},
        ).json()
        opened = c.post(
            "/v1/read",
            headers=AUTH,
            files={"image": ("p.png", png())},
            data={"profile_name": "lot", "open_reading": "1"},
        ).json()
    assert "other_texts" not in plain
    check({"$ref": "result.v1.json"}, opened)
    assert [(o["text"], o["kind_guess"]) for o in opened["other_texts"]] == [
        ("15950-1", "id"),
        ("ENTOMOLOGY", "header"),
    ]
    assert opened["tags"] == plain["tags"]


@dataclass
class StubLabelFallback(StubFallback):
    def answer(self, request: VisionRequest) -> StructuredAnswer:
        return StructuredAnswer(
            text=json.dumps(
                {
                    "tag": "GJ07966",
                    "terms": [
                        {
                            "term": "habitat",
                            "value": "wet meadow",
                            "raw": "Hab. wet meadow",
                            "confidence": 0.8,
                        }
                    ],
                    "additional_fields": [],
                    "raw_text": "Hab. wet meadow",
                }
            ),
            model=self.model,
            usage=Usage(500, 50),
        )


def label_client(fallback: Any = StubLabelFallback) -> TestClient:
    config = ServerConfig(
        token=TOKEN, fallback="fake", profiles={"lot": Profile.from_dict(PROFILE)}
    )
    return client(config, fallback=lambda spec: fallback())


def test_read_with_the_label_keeps_the_tags_and_adds_the_transcription() -> None:
    with label_client() as c:
        response = c.post(
            "/v1/read",
            headers=AUTH,
            files={"image": ("p.png", png())},
            data={"profile_name": "lot", "label": "1"},
        )
    assert response.status_code == 200
    body = response.json()
    check({"$ref": "result.v1.json"}, body)
    assert [t["text"] for t in body["tags"]] == ["GJ07966"]
    assert body["label"]["terms"] == [
        {"term": "habitat", "value": "wet meadow", "raw": "Hab. wet meadow", "confidence": 0.8}
    ]
    assert body["label"]["prompt"] == "darwin-core@4"
    assert body["api_usage"]["calls"] == 1


def test_label_only_route_returns_no_tags_and_takes_an_app_prompt() -> None:
    with label_client() as c:
        response = c.post(
            "/v1/label",
            headers=AUTH,
            files={"image": ("p.png", png())},
            data={"profile_name": "lot", "label_prompt": "Read the habitat."},
        )
    assert response.status_code == 200
    body = response.json()
    check({"$ref": "result.v1.json"}, body)
    assert body["tags"] == []
    assert body["label"]["prompt"] == "custom"


def test_without_a_provider_the_label_says_unavailable() -> None:
    with client() as c:
        response = c.post(
            "/v1/read",
            headers=AUTH,
            files={"image": ("p.png", png())},
            data={"profile_name": "lot", "label": "true"},
        )
    body = response.json()
    check({"$ref": "result.v1.json"}, body)
    assert [t["text"] for t in body["tags"]] == ["GJ07966"]
    assert body["label"]["error"] == {"reason": "unavailable"}


def test_label_prompt_is_served_and_long_prompts_are_refused() -> None:
    with label_client() as c:
        served = c.get("/v1/label/prompt", headers=AUTH)
        too_long = c.post(
            "/v1/read",
            headers=AUTH,
            files={"image": ("p.png", png())},
            data={"profile_name": "lot", "label": "1", "label_prompt": "x" * 8001},
        )
        assert c.get("/v1/label/prompt").status_code == 401
    assert served.status_code == 200
    check(
        API["paths"]["/v1/label/prompt"]["get"]["responses"]["200"]["content"]["application/json"][
            "schema"
        ],
        served.json(),
    )
    assert served.json()["name"] == "darwin-core@4"
    assert too_long.status_code == 400
    assert too_long.json()["error"]["code"] == "invalid_request"


def test_labels_can_have_their_own_provider() -> None:
    made: dict[str, StubFallback] = {}

    def factory(spec: str) -> StubFallback:
        made[spec] = StubLabelFallback(model=f"{spec}-model")
        return made[spec]

    config = ServerConfig(
        token=TOKEN,
        fallback="tags",
        label_fallback="labels",
        profiles={"lot": Profile.from_dict(PROFILE)},
    )
    with client(config, fallback=factory) as c:
        response = c.post(
            "/v1/label",
            headers=AUTH,
            files={"image": ("p.png", png())},
            data={"profile_name": "lot"},
        )
        assert c.get("/v1/health").json()["fallback"] == "fake:tags-model"
    assert response.status_code == 200
    assert response.json()["label"]["provider"] == "fake:labels-model"
    assert made["tags"].closed
    assert made["labels"].closed


def test_the_label_provider_comes_from_the_environment() -> None:
    config = ServerConfig.from_env(
        {"TAGSORT_ALLOW_NO_TOKEN": "1", "TAGSORT_LABEL_FALLBACK": "gemini:gemini-3.5-flash"}
    )
    assert config.label_fallback == "gemini:gemini-3.5-flash"
    assert ServerConfig.from_env({"TAGSORT_ALLOW_NO_TOKEN": "1"}).label_fallback is None


def test_the_label_provider_may_think_less(monkeypatch: pytest.MonkeyPatch) -> None:
    from tagsort import GeminiProvider
    from tagsort.server import _default_fallback

    config = ServerConfig.from_env(
        {"TAGSORT_ALLOW_NO_TOKEN": "1", "TAGSORT_LABEL_THINKING": "minimal"}
    )
    assert config.label_thinking == "minimal"
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    provider = _default_fallback("gemini:gemini-3.5-flash", thinking="minimal")
    assert isinstance(provider, GeminiProvider)
    assert provider.thinking_level == "minimal"
    with pytest.raises(TagSortError, match="gemini label provider only"):
        _default_fallback("openai", thinking="minimal")
    with pytest.raises(TagSortError, match="minimal, low, medium or high"):
        _default_fallback("gemini", thinking="none")


class RecordingLabelFallback(StubLabelFallback):
    seen: ClassVar[list[str]] = []

    def answer(self, request: VisionRequest) -> StructuredAnswer:
        self.seen.append(request.instructions)
        return super().answer(request)


def test_label_fields_are_passed_on_and_bad_ones_refused() -> None:
    fields = json.dumps([{"key": "trap", "description": "the trap used"}])
    with label_client(RecordingLabelFallback) as c:
        ok = c.post(
            "/v1/label",
            headers=AUTH,
            files={"image": ("p.png", png())},
            data={"profile_name": "lot", "label_fields": fields},
        )
        empty = c.post(
            "/v1/read",
            headers=AUTH,
            files={"image": ("p.png", png())},
            data={"profile_name": "lot", "label": "1", "label_fields": " "},
        )
        refused = [
            c.post(
                "/v1/read",
                headers=AUTH,
                files={"image": ("p.png", png())},
                data={"profile_name": "lot", "label": "1", "label_fields": bad},
            )
            for bad in (
                "not json",
                json.dumps({"trap": "x"}),
                json.dumps([{"key": "trap"}]),
                json.dumps([{"key": 1, "description": "x"}]),
                json.dumps([{"key": "trap", "description": "x"}] * 2),
                json.dumps([{"key": "habitat", "description": "x"}]),
            )
        ]
    assert ok.status_code == 200
    check({"$ref": "result.v1.json"}, ok.json())
    assert "- trap: the trap used" in RecordingLabelFallback.seen[0]
    assert empty.status_code == 200
    assert "## Fields" not in RecordingLabelFallback.seen[1]
    for response in refused:
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "invalid_request"
