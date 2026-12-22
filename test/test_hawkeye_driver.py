import importlib
import json

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("pydantic_ai")

from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from AFL.automation.vision.cameras import AmcrestNetworkCamera, USBCamera
from AFL.automation.vision.HawkEyeDriver import HawkEyeDriver

hawkeye_module = importlib.import_module("AFL.automation.vision.HawkEyeDriver")


@pytest.fixture
def afl_home(_set_test_afl_home):
    """AFL home of the drivers under test (set by conftest)."""
    return _set_test_afl_home


class FakeCamera:
    def __init__(self, value=100, error=None):
        self.value = value
        self.error = error
        self.reads = 0

    def read_frame(self):
        self.reads += 1
        if self.error:
            raise RuntimeError(self.error)
        return np.full((40, 60, 3), self.value, dtype=np.uint8)


def run_with(monkeypatch, driver, respond, model_name=None):
    """Run ``ask`` against a scripted model; ``respond(messages, info)`` returns a ModelResponse."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    build = driver._build_agent
    seen = {}

    def patched(effort=None, task="yes_no"):
        agent = build(effort, task)
        seen["task"] = task
        model = FunctionModel(respond, model_name=model_name)
        original = agent.run_sync
        agent.run_sync = lambda *a, **k: (seen.setdefault("prompt", a[0]), original(*a, model=model, **k))[1]
        return agent

    monkeypatch.setattr(driver, "_build_agent", patched)
    return seen


def final(answer="yes"):
    args = {"checks": [], "answer": answer, "confidence": 0.9, "evidence": "seen"}
    return ToolCallPart(tool_name="final_result", args=args)


def test_default_config_declares_usb_and_amcrest_cameras():
    cameras = hawkeye_module._DEFAULT_CUSTOM_CONFIG["cameras"]

    assert cameras["usb"]["_classname"] == "AFL.automation.vision.cameras.USBCamera"
    assert cameras["amcrest"]["_classname"] == "AFL.automation.vision.cameras.AmcrestNetworkCamera"


def test_accepts_afl_camera_objects():
    driver = HawkEyeDriver(cameras={
        "usb": USBCamera(camera_index=2, warmup_delay=0),
        "amcrest": AmcrestNetworkCamera(host="camera.example.invalid"),
    })

    assert list(driver.cameras) == ["usb", "amcrest"]


@pytest.mark.parametrize("cameras", [None, {}, {"bad": object()}, {"cls": USBCamera}])
def test_rejects_missing_or_invalid_cameras(cameras):
    with pytest.raises((TypeError, ValueError)):
        HawkEyeDriver(cameras=cameras)


def test_select_cameras():
    driver = HawkEyeDriver(cameras={"usb": FakeCamera(), "amcrest": FakeCamera(), "usb-2": FakeCamera()})

    assert driver._select_cameras("is the vial capped?") == ["usb", "amcrest", "usb-2"]
    assert driver._select_cameras("On the Amcrest camera, is the vial capped?") == ["amcrest"]
    assert driver._select_cameras("does usb-2 show a vial?") == ["usb-2"]
    assert driver._select_cameras("anything", "usb, amcrest") == ["usb", "amcrest"]
    with pytest.raises(KeyError):
        driver._select_cameras("anything", "nope")


def test_ask_overviews_named_camera_and_agent_can_snapshot_another(monkeypatch):
    usb, amcrest = FakeCamera(50), FakeCamera(200)
    driver = HawkEyeDriver(overrides={"camera_descriptions": {"usb": "deck view"}, "max_total_tokens": 10**9},
                      cameras={"usb": usb, "amcrest": amcrest})
    calls = []

    def respond(messages, info: AgentInfo):
        calls.append(len(messages))
        if len(calls) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name="snapshot", args={"camera": "amcrest"})])
        if len(calls) == 2:
            return ModelResponse(parts=[ToolCallPart(tool_name="zoom", args={"x0": 0, "y0": 0, "x1": 0.5, "y1": 0.5, "frame": 1})])
        return ModelResponse(parts=[final("yes")])

    seen = run_with(monkeypatch, driver, respond)
    result = driver.ask("On the usb camera, is the vial present?")

    assert result.get("error") is None, result.get("error")
    assert result["answer"] == "yes"
    assert result["cameras"] == ["usb"]
    assert (usb.reads, amcrest.reads) == (1, 1)
    assert result["tool_calls"] == 2 and result["frames"] == 2
    assert set(result["snapshots"]) == {"usb", "amcrest"}
    assert result["snapshot"] == result["snapshots"]["usb"]
    assert "Overview frame 0 (camera usb)" in seen["prompt"][2]
    saved = json.loads((driver.path / "HawkEye" / "last_result.json").read_text())
    assert saved["answer"] == "yes"


def test_one_image_per_camera_is_overwritten_on_every_grab(afl_home):
    usb = FakeCamera(10)
    driver = HawkEyeDriver(cameras={"usb": usb, "amcrest": FakeCamera(20)})
    out = afl_home / "HawkEye"

    driver._grab("usb")
    first = (out / "usb.jpg").read_bytes()
    usb.value = 240
    driver._grab("usb")
    driver._grab("usb")

    assert sorted(p.name for p in out.iterdir()) == ["usb.jpg"]
    assert (out / "usb.jpg").read_bytes() != first
    driver._grab("amcrest")
    assert sorted(p.name for p in out.iterdir()) == ["amcrest.jpg", "usb.jpg"]


def test_repeated_questions_do_not_accumulate_files(monkeypatch, afl_home):
    driver = HawkEyeDriver(cameras={"usb": FakeCamera()})
    run_with(monkeypatch, driver, lambda messages, info: ModelResponse(parts=[final("yes")]))

    for _ in range(3):
        result = driver.ask("is the vial present?")

    assert result["snapshots"] == {"usb": str(afl_home / "HawkEye" / "usb.jpg")}
    assert sorted(p.name for p in (afl_home / "HawkEye").iterdir()) == ["last_result.json", "usb.jpg"]


def test_save_results_off_writes_nothing(afl_home):
    driver = HawkEyeDriver(overrides={"save_results": False}, cameras={"usb": FakeCamera()})

    driver._grab("usb")

    assert not (afl_home / "HawkEye").exists() or not any((afl_home / "HawkEye").iterdir())


def test_unavailable_camera_is_reported_but_others_still_answer(monkeypatch):
    driver = HawkEyeDriver(cameras={"usb": FakeCamera(), "amcrest": FakeCamera(error="offline")})
    seen = run_with(monkeypatch, driver, lambda messages, info: ModelResponse(parts=[final("no")]))

    result = driver.ask("is the vial present?")

    assert result["answer"] == "no"
    assert any("Camera 'amcrest' unavailable" in str(p) for p in seen["prompt"])
    assert set(result["snapshots"]) == {"usb"}


def test_all_cameras_unavailable_gives_no_answer():
    driver = HawkEyeDriver(cameras={"usb": FakeCamera(error="offline")})

    result = driver.ask("is the vial present?")

    assert result["answer"] is None
    assert "No frames" in result["error"]


def test_preview_per_camera():
    driver = HawkEyeDriver(cameras={"usb": FakeCamera(), "amcrest": FakeCamera(error="offline")})

    previews = driver.preview()

    assert previews["usb"]["preview"].endswith("preview-usb.jpg")
    assert "offline" in previews["amcrest"]["error"]



@pytest.mark.parametrize("question, expected", [
    ("Was an uncapped vial placed at 3A1? (3A1 is well A1.)", "yes_no"),
    ("On the usb camera, is the vial present?", "yes_no"),
    ("does the rack hold 6 vials", "yes_no"),
    ("How far must the tip move in x and y (mm)?", "short"),
    ("Is the tip left or right of the vial?", "short"),
    ("Where is the vial?", "short"),
    ("Describe the deck.", "short"),
])
def test_question_type_auto(question, expected):
    assert HawkEyeDriver._question_type(question) == expected


def test_question_type_override():
    assert HawkEyeDriver._question_type("Where is the vial?", "yes_no") == "yes_no"
    assert HawkEyeDriver._question_type("Is the vial there?", "short") == "short"
    with pytest.raises(ValueError):
        HawkEyeDriver._question_type("Is it?", "essay")


def short(answer):
    return ToolCallPart(tool_name="final_result",
                        args={"answer": answer, "confidence": 0.8, "evidence": "tip seen at rim"})


def test_short_answer_is_requested_and_too_long_answers_are_retried(monkeypatch):
    driver = HawkEyeDriver(overrides={"max_total_tokens": 10**9, "max_answer_tokens": 20},
                      cameras={"usb": FakeCamera()})
    replies = iter([short("word " * 40), short("dx=0.4 dy=-0.2")])

    def respond(messages, info: AgentInfo):
        return ModelResponse(parts=[next(replies)])

    seen = run_with(monkeypatch, driver, respond)
    result = driver.ask("How far must the tip move in x and y, in mm?")

    assert result.get("error") is None, result.get("error")
    assert result["answer_type"] == "short"
    assert result["answer"] == "dx=0.4 dy=-0.2"
    assert result["checks"] == []
    assert seen["task"] == "short"
    assert "at most 15 words" in driver._task_text("short")["task_answer"]


def test_yes_no_result_reports_answer_type(monkeypatch):
    driver = HawkEyeDriver(overrides={"max_total_tokens": 10**9}, cameras={"usb": FakeCamera()})
    run_with(monkeypatch, driver, lambda messages, info: ModelResponse(parts=[final("no")]))

    result = driver.ask("Is the vial capped?")

    assert (result["answer_type"], result["answer"]) == ("yes_no", "no")


def test_invalid_answer_type_is_reported_not_raised():
    driver = HawkEyeDriver(cameras={"usb": FakeCamera()})

    result = driver.ask("Is the vial capped?", answer_type="essay")

    assert result["answer"] is None and result["error"].startswith("ValueError")


class FakePTZCamera(FakeCamera):
    def __init__(self):
        super().__init__()
        self.presets = []

    def read_frame(self, preset_location=None):
        self.presets.append(preset_location)
        return super().read_frame()


@pytest.mark.parametrize("question, expected", [
    ("Using the amcrest camera at preset 2, where is the tip?", {"amcrest": 2}),
    ("From the amcrest preset 12 view, is the vial there?", {"amcrest": 12}),
    ("Using the usb camera and the amcrest camera (at its preset #3), where is the tip?", {"amcrest": 3}),
    ("Using the amcrest camera, where is the tip?", {}),
    ("Using the usb camera, is preset 2 relevant?", {}),
])
def test_question_presets(question, expected):
    driver = HawkEyeDriver(cameras={"usb": FakeCamera(), "amcrest": FakePTZCamera()})

    assert driver._question_presets(question) == expected


def test_preset_on_camera_without_presets_is_rejected():
    driver = HawkEyeDriver(cameras={"usb": FakeCamera()})

    with pytest.raises(ValueError, match="does not support presets"):
        driver._question_presets("Using the usb camera at preset 2, is the vial there?")


def test_question_preset_is_used_for_overview_and_snapshots(monkeypatch):
    usb, amcrest = FakeCamera(), FakePTZCamera()
    driver = HawkEyeDriver(overrides={"max_total_tokens": 10**9}, cameras={"usb": usb, "amcrest": amcrest})
    calls = []

    def respond(messages, info: AgentInfo):
        calls.append(1)
        if len(calls) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name="snapshot", args={"camera": "amcrest"})])
        return ModelResponse(parts=[short("dx=0.1 dy=0.0")])

    seen = run_with(monkeypatch, driver, respond)
    result = driver.ask("Using the usb camera and the amcrest camera at preset 2, how far is the tip off centre?")

    assert result.get("error") is None, result.get("error")
    assert result["cameras"] == ["usb", "amcrest"]
    assert result["presets"] == {"amcrest": 2}
    assert amcrest.presets == [2, 2]  # overview and the agent's fresh snapshot
    assert usb.reads == 1
    assert any("camera amcrest, preset 2" in str(part) for part in seen["prompt"])


def test_question_is_followed_by_a_cache_point(monkeypatch):
    from pydantic_ai.messages import CachePoint

    driver = HawkEyeDriver(overrides={"max_total_tokens": 10**9, "question_cache_ttl": "1h"},
                      cameras={"usb": FakeCamera()})
    seen = run_with(monkeypatch, driver, lambda messages, info: ModelResponse(parts=[final("yes")]))

    driver.ask("Is the vial capped?")

    assert seen["prompt"][0] == "Question: Is the vial capped?"
    assert isinstance(seen["prompt"][1], CachePoint) and seen["prompt"][1].ttl == "1h"


def test_question_cache_can_be_disabled(monkeypatch):
    from pydantic_ai.messages import CachePoint

    driver = HawkEyeDriver(overrides={"max_total_tokens": 10**9, "question_cache_ttl": ""},
                      cameras={"usb": FakeCamera()})
    seen = run_with(monkeypatch, driver, lambda messages, info: ModelResponse(parts=[final("yes")]))

    driver.ask("Is the vial capped?")

    assert not any(isinstance(part, CachePoint) for part in seen["prompt"])


def billed(parts, input_tokens=1_000_000, output_tokens=100_000, cache_read=500_000, cache_write=100_000):
    from pydantic_ai.usage import RequestUsage

    return ModelResponse(parts=parts, provider_name="anthropic", usage=RequestUsage(
        input_tokens=input_tokens, output_tokens=output_tokens,
        cache_read_tokens=cache_read, cache_write_tokens=cache_write))


def test_each_answer_logs_its_cost_and_the_total_since_the_driver_started(monkeypatch):
    driver = HawkEyeDriver(overrides={"max_total_tokens": 10**9}, cameras={"usb": FakeCamera()})
    assert driver.usage_totals["queries"] == 0 and driver.usage_totals["cost_usd"] == 0
    lines = []
    monkeypatch.setattr(driver, "log_info", lines.append)
    run_with(monkeypatch, driver, lambda messages, info: billed([final()]), model_name="claude-opus-5-5")

    first = driver.ask("Is the vial capped?")
    second = driver.ask("Is the vial capped?")

    # Opus 5.5: 400k uncached in x $4 + 500k cache read x $0.20 + 100k cache write x $5 + 100k out x $20 per 1M.
    assert first["usage"]["cost_usd"] == pytest.approx(4.2)
    assert first["usage"]["input_tokens"] == 1_000_000 and first["usage"]["output_tokens"] == 100_000
    assert second["usage_totals"]["queries"] == 2
    assert second["usage_totals"]["cost_usd"] == pytest.approx(8.4)
    assert second["usage_totals"]["input_tokens"] == 2_000_000
    assert driver.usage_totals == second["usage_totals"]
    cost_lines = [line for line in lines if line.startswith("HawkEye cost:")]
    assert len(cost_lines) == 2
    assert "this query $4.2000, 1,100,000 tokens" in cost_lines[0]
    assert "total since start over 2 queries $8.4000, 2,200,000 tokens" in cost_lines[1]
    assert "500,000 cache read + 100,000 cache write" in cost_lines[1]


def test_totals_start_at_zero_for_each_driver(monkeypatch):
    first = HawkEyeDriver(overrides={"max_total_tokens": 10**9}, cameras={"usb": FakeCamera()})
    run_with(monkeypatch, first, lambda messages, info: billed([final()]), model_name="claude-opus-5-5")
    first.ask("Is the vial capped?")

    assert HawkEyeDriver(cameras={"usb": FakeCamera()}).usage_totals["queries"] == 0


def test_tokens_spent_by_a_failed_run_are_still_counted(monkeypatch):
    driver = HawkEyeDriver(overrides={"max_total_tokens": 1000}, cameras={"usb": FakeCamera()})
    run_with(monkeypatch, driver, lambda messages, info: billed([final()]), model_name="claude-opus-5-5")

    result = driver.ask("Is the vial capped?")

    assert result["error"] and result["answer"] is None  # Over the token budget.
    assert result["usage"]["input_tokens"] == 1_000_000 and result["usage"]["cost_usd"] == pytest.approx(4.2)
    assert driver.usage_totals["queries"] == 1


def test_unpriced_responses_are_counted_in_tokens_and_flagged(monkeypatch):
    driver = HawkEyeDriver(overrides={"max_total_tokens": 10**9}, cameras={"usb": FakeCamera()})
    lines = []
    monkeypatch.setattr(driver, "log_info", lines.append)
    monkeypatch.setattr(driver, "log_warning", lambda message: None)
    run_with(monkeypatch, driver, lambda messages, info: billed([final()]), model_name="not-a-priced-model")

    result = driver.ask("Is the vial capped?")

    assert result["usage"]["cost_usd"] == 0 and result["usage"]["unpriced_responses"] == 1
    assert result["usage_totals"]["output_tokens"] == 100_000
    assert "1 unpriced response(s) not in USD" in lines[-1]


def test_cost_is_saved_with_the_last_result(monkeypatch, afl_home):
    driver = HawkEyeDriver(overrides={"max_total_tokens": 10**9}, cameras={"usb": FakeCamera()})
    run_with(monkeypatch, driver, lambda messages, info: billed([final()]), model_name="claude-opus-5-5")

    driver.ask("Is the vial capped?")

    saved = json.loads((driver._output_dir / "last_result.json").read_text())
    assert saved["usage"]["cost_usd"] == pytest.approx(4.2) and saved["usage_totals"]["queries"] == 1
