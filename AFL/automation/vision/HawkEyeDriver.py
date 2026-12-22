"""HawkEyeDriver: a camera-backed, LLM-driven visual question answerer.

On request the driver grabs a frame from one or more named cameras and hands
them to a Claude agent (Pydantic AI) that can grab fresh frames, zoom/enhance
regions and consult reference images -- within a fixed tool/token budget --
before answering. Yes/no questions get a structured yes/no verdict with
per-condition evidence; any other question gets a short one-sentence answer
capped at ``max_answer_tokens``.

Cameras are passed as ``cameras={name: camera}``; each camera is an AFL
camera object with a ``read_frame()`` method returning a BGR ``numpy`` image,
e.g. ``AFL.automation.vision.cameras.USBCamera`` or
``AFL.automation.vision.cameras.AmcrestNetworkCamera``. Like other
drivers' hardware objects they are declared as ``_classname`` entries in the
launch config (see ``_DEFAULT_CUSTOM_CONFIG``). Questions may name a camera
("on the amcrest camera, ..."); otherwise all cameras are used. A question can
also point a camera that supports PTZ presets (``read_frame(preset_location=N)``)
at a saved viewpoint: "... the amcrest camera at preset 2 ...".

With ``save_results`` on, the driver keeps exactly one image per camera,
``<AFL home>/HawkEye/<camera>.jpg``, replaced every time a frame is grabbed
from that camera, plus ``last_result.json`` for the most recent question, so
images never pile up on disk.

Credentials come from the environment exactly as the Anthropic SDK resolves
them: Microsoft Foundry (``ANTHROPIC_FOUNDRY_API_KEY`` plus
``ANTHROPIC_FOUNDRY_BASE_URL`` or ``ANTHROPIC_FOUNDRY_RESOURCE``) or the
first-party API (``ANTHROPIC_API_KEY`` / ``ant auth login``).
"""

import dataclasses
import datetime
import inspect
import json
import os
import pathlib
import re
import tempfile
import threading
import time
from typing import Literal

import lazy_loader as lazy
import numpy as np
from pydantic import BaseModel, Field

from AFL.automation.APIServer.Driver import Driver

cv2 = lazy.load("cv2", require="AFL-automation[vision]")
# Keep instrument-server logs clean and offline-friendly.
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")


class Check(BaseModel):
    condition: str = Field(description="One atomic visual condition taken from the question.")
    satisfied: bool
    observation: str = Field(description="What was actually seen that decides this condition.")


class Verdict(BaseModel):
    checks: list[Check]
    answer: Literal["yes", "no"]
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str = Field(description="One or two sentences justifying the answer.")


class ShortAnswer(BaseModel):
    answer: str = Field(description="One short sentence that directly answers the question.")
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str = Field(description="One short sentence: what was seen that supports the answer.")


@dataclasses.dataclass
class _Session:
    frames: list  # [(camera_name, bgr_frame), ...]; index = global frame number
    presets: dict = dataclasses.field(default_factory=dict)  # camera name -> PTZ preset for this question
    tool_calls: int = 0
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)

    def add(self, camera, frame):
        with self.lock:
            self.frames.append((camera, frame))
            return len(self.frames) - 1


INSTRUCTIONS = """\
You are a meticulous visual inspector for a laboratory automation platform. {task_intro}

Cameras (name: view):
{cameras}

Every captured frame has a number and belongs to one camera. Every image carries a faint
coordinate grid: x runs 0->1 left->right and y runs 0->1 top->bottom across the FULL frame of
that camera. Zoomed views keep these frame coordinates on their tick labels, so you can zoom
further by reading the labels. Coordinates never transfer between cameras. If the question
names a camera, judge with that camera; other cameras may only corroborate.

Method:
{task_method}
2. Localise the region of interest from the overview, the scene description and visible
   landmarks; never assume a location you have not verified.
3. Zoom on every region whose condition depends on small details (caps, liquid level, labels,
   seating) before judging it. Use enhance=true for dark, low-contrast or glare-affected
   regions. Zoom statistics give objective support (e.g. brightness/saturation inside a vial).
4. Take a new snapshot (of any listed camera) only if the scene may have changed, the view is
   blurred, occluded or glared, or another camera is needed to see the target. Compare against
   reference images when one is relevant.

{task_answer} Calibrate confidence to the evidence (lower it for
occlusion, glare or ambiguity). You have at most {max_tool_calls} tool calls; when a tool says
the budget is exhausted, answer immediately with the evidence you already have.

Scene description:
{scene}
{references}"""

TASKS = {
    "yes_no": {
        "output_type": Verdict,
        "task_intro": "You answer a\nyes/no question about what one or more fixed cameras currently see.",
        "task_method": "1. Split the question into atomic visual conditions (presence, location, state such as\n"
                       "   capped/uncapped or empty/filled, count, colour, ...).",
        "task_answer": 'Answer "yes" only if every condition is visually confirmed; answer "no" if any condition is\n'
                       "contradicted or the target cannot be found.",
    },
    "short": {
        "output_type": ShortAnswer,
        "task_intro": "You answer a\nquestion about what one or more fixed cameras currently see in one short sentence.",
        "task_method": "1. Identify what the question asks for (a location, state, count, colour, distance or offset,\n"
                       "   ...) and the objects, edges or centres it depends on, with any units and sign\n"
                       "   conventions exactly as the question defines them.",
        "task_answer": "Answer in one short sentence of at most {max_answer_words} words, in the format the question\n"
                       "asks for. Convert image distances to physical units only through known sizes stated in the\n"
                       "question or scene, measured next to the objects concerned (perspective changes the scale;\n"
                       "for oblique views use the dimension that is not foreshortened). If the answer cannot be\n"
                       "determined, say so in the sentence; never state a value you did not observe.",
    },
}
# A question is yes/no when it opens with an auxiliary verb (optionally after a
# lead-in such as "On the usb camera,") and is not a wh- or "A or B" question.
_AUXILIARY_START = re.compile(
    r"(is|are|was|were|am|do|does|did|has|have|had|can|could|will|would|should|shall|may|might|must)\b",
    re.IGNORECASE)
_OPEN_QUESTION = re.compile(r"\b(how|what|which|where|when|who|whom|whose|why|or)\b", re.IGNORECASE)


class HawkEyeDriver(Driver):
    """Answer yes/no questions about named cameras' views with a Claude vision agent.

    Parameters
    ----------
    cameras : dict
        ``{name: camera}``; each camera must have ``read_frame() -> BGR ndarray``.
        The launcher builds them from ``_classname`` entries in the config.
    overrides : dict, optional
        Configuration overrides for PersistentConfig.
    """

    defaults = {
        "camera_descriptions": {},  # camera name -> what that camera sees (landmarks, coordinates)
        "model": "claude-opus-5-5",
        "provider": "auto",  # auto | foundry | anthropic
        "foundry_base_url": "",  # blank = ANTHROPIC_FOUNDRY_BASE_URL / _RESOURCE env; set real value in afl-configs
        "effort": "medium",  # low | medium | high | xhigh | max
        "max_tokens": 16000,
        "max_answer_tokens": 60,
        # Prompt-cache the question text (after the cached instructions and tools) so a
        # repeated question is read from cache: "5m", "1h" (2x write cost) or "" (off).
        "question_cache_ttl": "5m",  # cap on short (non yes/no) answers; ~0.75 words per token
        "max_tool_calls": 8,
        "max_snapshots": 3,  # frames per camera per question, including the overview
        "max_total_tokens": 250000,
        "image_max_side": 1568,
        "grid": True,
        "scene_description": "",
        "reference_images": {},  # name -> {"path": ..., "description": ...}
        "save_results": True,  # keep the newest image per camera and last_result.json under HawkEye/
    }

    def __init__(self, cameras, overrides=None):
        if not isinstance(cameras, dict) or not cameras:
            raise ValueError("cameras must be a non-empty {name: camera} dict")
        for name, camera in cameras.items():
            if isinstance(camera, type) or not callable(getattr(camera, "read_frame", None)):
                raise TypeError(f"Camera {name!r} must be a camera object with read_frame(), got {camera!r}.")
        Driver.__init__(self, name="HawkEyeDriver", defaults=self.gather_defaults(), overrides=overrides)
        self.last_result = None
        self.cameras = {str(name): camera for name, camera in cameras.items()}
        self._camera_locks = {name: threading.Lock() for name in self.cameras}
        # Spend since this driver started; logged after every answered question.
        self._usage_lock = threading.Lock()
        self.usage_totals = {"queries": 0, "cost_usd": 0.0, "unpriced_responses": 0, "input_tokens": 0,
                             "cache_read_tokens": 0, "cache_write_tokens": 0, "output_tokens": 0}

    # ------------------------------------------------------------------ camera
    def _grab(self, camera, preset=None):
        """Return the newest BGR frame from the named camera, from PTZ ``preset`` if given."""
        if camera not in self.cameras:
            raise KeyError(f"Unknown camera {camera!r}; available: {sorted(self.cameras)}")
        with self._camera_locks[camera]:
            if preset is None:
                frame = self.cameras[camera].read_frame()
            else:
                frame = self.cameras[camera].read_frame(preset_location=preset)
        if frame is None:
            raise RuntimeError(f"Camera {camera!r} returned no frame.")
        if self.config.get("save_results", True):
            self._save_snapshot(camera, frame)
        return frame

    @property
    def _output_dir(self):
        out = self.path / "HawkEye"
        out.mkdir(parents=True, exist_ok=True)
        return out

    def _snapshot_path(self, camera):
        return self._output_dir / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', camera)}.jpg"

    @staticmethod
    def _replace_file(path, write):
        """Write via a temporary sibling and rename, so readers never see a partial file."""
        fd, tmp = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=path.suffix, dir=str(path.parent))
        os.close(fd)
        try:
            write(tmp)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def _save_snapshot(self, camera, frame):
        """Overwrite this camera's single saved image with ``frame``."""
        def write(tmp):
            if not cv2.imwrite(tmp, frame):
                raise RuntimeError("OpenCV could not encode the frame.")
        try:
            self._replace_file(self._snapshot_path(camera), write)
        except Exception as exc:
            self.log_warning(f"HawkEye could not save the {camera!r} snapshot: {exc}")

    def _select_cameras(self, question, cameras=""):
        """Cameras for the overview: explicit list, else those named in the question, else all."""
        if isinstance(cameras, str):
            cameras = [c.strip() for c in cameras.split(",") if c.strip()]
        if cameras:
            unknown = [c for c in cameras if c not in self.cameras]
            if unknown:
                raise KeyError(f"Unknown camera(s) {unknown}; available: {sorted(self.cameras)}")
            return list(cameras)
        named = [c for c in self.cameras if re.search(rf"(?<![\w-]){re.escape(c)}(?![\w-])", question, re.I)]
        return named or list(self.cameras)

    @staticmethod
    def _camera_label(camera, presets):
        return f"camera {camera}" + (f", preset {presets[camera]}" if camera in presets else "")

    def _question_presets(self, question):
        """``{camera: preset}`` for phrases such as "amcrest camera at preset 2" in the question."""
        presets = {}
        for name, camera in self.cameras.items():
            match = re.search(
                rf"(?<![\w-]){re.escape(name)}(?![\w-])(?:\s+camera)?[\s,(]*(?:at|from|in|on|using)?\s*"
                rf"(?:its\s+|the\s+)?preset(?:[\s_]+location)?\s*(?:#|no\.?|number)?\s*(\d+)",
                question, re.IGNORECASE)
            if match is None:
                continue
            try:
                supports = "preset_location" in inspect.signature(camera.read_frame).parameters
            except (TypeError, ValueError):
                supports = False
            if not supports:
                raise ValueError(f"Camera {name!r} ({type(camera).__name__}) does not support presets.")
            presets[name] = int(match.group(1))
        return presets

    def _render(self, frame, box=(0.0, 0.0, 1.0, 1.0), enhance=False):
        """Crop ``box`` (global 0-1 coords), upscale, optionally enhance, overlay grid; return (jpeg, stats)."""
        from pydantic_ai import BinaryContent

        h, w = frame.shape[:2]
        x0, x1 = sorted(np.clip([box[0], box[2]], 0.0, 1.0))
        y0, y1 = sorted(np.clip([box[1], box[3]], 0.0, 1.0))
        x1, y1 = max(x1, min(x0 + 0.02, 1.0)), max(y1, min(y0 + 0.02, 1.0))
        crop = frame[int(y0 * h): max(int(y1 * h), int(y0 * h) + 1), int(x0 * w): max(int(x1 * w), int(x0 * w) + 1)]

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        b, g, r = crop.reshape(-1, 3).mean(axis=0)
        stats = {
            "box": [round(float(v), 3) for v in (x0, y0, x1, y1)],
            "pixels": [int(crop.shape[1]), int(crop.shape[0])],
            "mean_rgb": [round(float(r)), round(float(g)), round(float(b))],
            "brightness": round(float(hsv[..., 2].mean()) / 255, 3),
            "saturation": round(float(hsv[..., 1].mean()) / 255, 3),
            "glare_fraction": round(float((hsv[..., 2] > 245).mean()), 3),
        }

        if enhance:
            lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
            lab[..., 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[..., 0])
            crop = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            crop = cv2.addWeighted(crop, 1.6, cv2.GaussianBlur(crop, (0, 0), 3), -0.6, 0)
        side = int(self.config["image_max_side"])
        scale = side / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)

        if self.config.get("grid", True):
            ch, cw = crop.shape[:2]
            span = max(x1 - x0, y1 - y0)
            step = next(s for s in (0.1, 0.05, 0.02, 0.01, 0.005, 0.002) if span / s >= 4)
            overlay = crop.copy()
            for axis, (lo, hi), n in (("x", (x0, x1), cw), ("y", (y0, y1), ch)):
                for k in range(int(np.ceil(lo / step)), int(np.floor(hi / step)) + 1):
                    v = k * step
                    p = int(round((v - lo) / (hi - lo) * n))
                    pt1, pt2 = ((p, 0), (p, ch)) if axis == "x" else ((0, p), (cw, p))
                    cv2.line(overlay, pt1, pt2, (0, 255, 255), 1)
                    org = (p + 3, 16) if axis == "x" else (3, p - 4)
                    for color, thick in (((0, 0, 0), 3), ((0, 255, 255), 1)):
                        cv2.putText(crop, f"{v:g}", org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, thick)
            crop = cv2.addWeighted(overlay, 0.35, crop, 0.65, 0)

        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return BinaryContent(buf.tobytes(), media_type="image/jpeg"), stats

    # ------------------------------------------------------------------- agent
    def _max_answer_words(self):
        return max(1, int(int(self.config["max_answer_tokens"]) * 0.75))

    def _too_long(self, text):
        return len(text.split()) > self._max_answer_words() or len(text) > 6 * int(self.config["max_answer_tokens"])

    def _task_text(self, task):
        return {k: (v.format(max_answer_words=self._max_answer_words()) if k == "task_answer" else v)
                for k, v in TASKS[task].items() if k != "output_type"}

    @staticmethod
    def _question_type(question, answer_type="auto"):
        """``"yes_no"`` or ``"short"``; ``auto`` reads the question's leading verb."""
        answer_type = (answer_type or "auto").strip().lower().replace("/", "_").replace("-", "_")
        if answer_type in ("yes_no", "yesno", "bool"):
            return "yes_no"
        if answer_type in ("short", "text", "sentence"):
            return "short"
        if answer_type != "auto":
            raise ValueError(f"answer_type must be auto, yes_no or short, got {answer_type!r}")
        first = question.split("?", 1)[0].strip()
        clauses = [first] + ([first.split(",", 1)[1].strip()] if "," in first else [])
        if _OPEN_QUESTION.search(first) or not any(_AUXILIARY_START.match(c) for c in clauses):
            return "short"
        return "yes_no"

    def _build_agent(self, effort=None, task="yes_no"):
        try:
            import anthropic
            from pydantic_ai import Agent, BinaryContent, ModelRetry, RunContext
            from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
            from pydantic_ai.providers.anthropic import AnthropicProvider
        except ImportError as exc:
            raise ImportError("HawkEyeDriver needs pydantic-ai: pip install 'AFL-automation[vision-agent]'") from exc

        cfg = self.config
        foundry_env = any(os.environ.get(k) for k in
                          ("ANTHROPIC_FOUNDRY_API_KEY", "ANTHROPIC_FOUNDRY_BASE_URL", "ANTHROPIC_FOUNDRY_RESOURCE"))
        use_foundry = cfg["provider"] == "foundry" or (cfg["provider"] == "auto" and foundry_env)
        if use_foundry:  # explicit config wins; otherwise ANTHROPIC_FOUNDRY_BASE_URL / _RESOURCE
            client = anthropic.AsyncAnthropicFoundry(base_url=cfg.get("foundry_base_url") or None)
        else:
            client = anthropic.AsyncAnthropic()
        model = AnthropicModel(cfg["model"], provider=AnthropicProvider(anthropic_client=client))

        refs = cfg.get("reference_images") or {}
        ref_text = ("\nReference images (use the `reference` tool):" +
                    "".join(f"\n- {n}: {s.get('description', '')}" for n, s in refs.items())) if refs else ""
        descriptions = cfg.get("camera_descriptions") or {}
        camera_text = "\n".join(f"- {n}: {descriptions.get(n) or '(no description)'}" for n in self.cameras)
        agent = Agent(
            model,
            deps_type=_Session,
            output_type=TASKS[task]["output_type"],
            instructions=INSTRUCTIONS.format(max_tool_calls=cfg["max_tool_calls"],
                                             **self._task_text(task),
                                             cameras=camera_text,
                                             scene=cfg.get("scene_description") or "(none given)",
                                             references=ref_text),
            model_settings=AnthropicModelSettings(
                max_tokens=int(cfg["max_tokens"]),
                anthropic_effort=effort or cfg["effort"],
                anthropic_cache_instructions=True,
                anthropic_cache_tool_definitions=True,
                anthropic_cache_messages=True,
            ),
            retries=2,
        )

        if task == "short":
            @agent.output_validator
            def short_enough(output: ShortAnswer) -> ShortAnswer:
                if self._too_long(output.answer):
                    raise ModelRetry(f"Answer is too long; restate it in at most "
                                     f"{self._max_answer_words()} words.")
                return output

        def spend(ctx):
            ctx.deps.tool_calls += 1
            if ctx.deps.tool_calls > cfg["max_tool_calls"]:
                return "Tool budget exhausted - give your final answer now."
            return None

        @agent.tool
        def snapshot(ctx: RunContext[_Session], camera: str) -> list:
            """Grab a fresh frame from a camera (scene may have changed, view blurred/occluded/glared, or another camera is needed).

            Args:
                camera: Name of the camera to capture from.
            """
            if msg := spend(ctx):
                return [msg]
            if camera not in self.cameras:
                return [f"Unknown camera {camera!r}; available: {sorted(self.cameras)}"]
            if sum(c == camera for c, _ in ctx.deps.frames) >= cfg["max_snapshots"]:
                return [f"Snapshot budget for {camera!r} exhausted - use zoom on existing frames."]
            try:
                img = self._grab(camera, ctx.deps.presets.get(camera))
            except Exception as exc:
                return [f"Camera {camera!r} unavailable: {type(exc).__name__}: {exc}"]
            index = ctx.deps.add(camera, img)
            image, stats = self._render(img)
            return [f"frame {index} ({self._camera_label(camera, ctx.deps.presets)}): {json.dumps(stats)}", image]

        @agent.tool
        def zoom(ctx: RunContext[_Session], x0: float, y0: float, x1: float, y1: float,
                 enhance: bool = False, frame: int = -1) -> list:
            """Magnified view of a box of a captured frame, with pixel statistics of the box.

            Args:
                x0: Left edge, 0-1 coordinate of that frame.
                y0: Top edge, 0-1 coordinate of that frame.
                x1: Right edge, 0-1 coordinate of that frame.
                y1: Bottom edge, 0-1 coordinate of that frame.
                enhance: Apply local contrast equalisation and sharpening.
                frame: Number of the captured frame to inspect (-1 = latest of any camera).
            """
            if msg := spend(ctx):
                return [msg]
            try:
                camera, img = ctx.deps.frames[frame]
            except IndexError:
                return [f"No frame {frame}; captured frames are 0-{len(ctx.deps.frames) - 1}."]
            image, stats = self._render(img, (x0, y0, x1, y1), enhance)
            return [f"camera {camera}: {json.dumps(stats)}", image]

        if refs:
            @agent.tool
            def reference(ctx: RunContext[_Session], name: str) -> list:
                """Show a stored reference image by name."""
                if msg := spend(ctx):
                    return [msg]
                if name not in refs:
                    return [f"Unknown reference {name!r}; available: {sorted(refs)}"]
                ref = cv2.imread(os.path.expanduser(refs[name]["path"]))
                if ref is None:
                    return [f"Reference {name!r} could not be read."]
                ok, buf = cv2.imencode(".jpg", ref, [cv2.IMWRITE_JPEG_QUALITY, 90])
                return [refs[name].get("description", name), BinaryContent(buf.tobytes(), media_type="image/jpeg")]

        return agent

    # -------------------------------------------------------------- public API
    @Driver.queued(qb={
        "button_text": "Ask camera",
        "params": {
            "question": {"label": "Question", "type": "text", "default": ""},
            "cameras": {"label": "Cameras (comma-separated, blank = auto)", "type": "text", "default": ""},
            "answer_type": {"label": "Answer type (auto | yes_no | short)", "type": "text", "default": "auto"},
            "effort": {"label": "Effort (blank = config)", "type": "text", "default": ""},
        },
    })
    def ask(self, question, cameras="", effort="", answer_type="auto", **kwargs):
        """Answer a question about the current camera views.

        Parameters
        ----------
        question : str
            Visual question. Yes/no questions ("is there an empty, uncapped
            vial on the temperature module in slot 3?") get a yes/no verdict;
            others ("how far is the tip from the vial centre, in mm?") get a
            short sentence. It may name cameras ("on the usb camera, ...") and
            PTZ presets for cameras that support them ("the amcrest camera at
            preset 2"); a camera's preset applies to all its frames for this
            question.
        cameras : str or list, optional
            Cameras to capture overviews from (comma-separated names). Blank
            uses the cameras named in the question, or all cameras if none
            are named. The agent may still snapshot any camera.
        effort : str, optional
            Override the configured reasoning effort for this question.
        answer_type : str, optional
            ``auto`` (default; decided from the question's wording),
            ``yes_no`` or ``short``.

        Returns
        -------
        dict
            ``answer_type``; ``answer`` ("yes"/"no" or a short sentence; None
            if the run failed or exceeded its hard budget); ``confidence``;
            ``evidence``; ``checks`` (per-condition, yes/no only); usage
            counters; the overview ``cameras`` and their ``presets``; the saved
            ``snapshots`` per camera and ``snapshot`` (first saved path);
            ``usage`` (this question's ``cost_usd`` and tokens) and
            ``usage_totals`` (the same since the driver started, with
            ``queries``). Both are also logged after every answer.
        """
        result = {"question": question, "answer_type": None, "answer": None, "confidence": 0.0,
                  "evidence": "", "checks": []}
        try:
            result["answer_type"] = self._question_type(question, answer_type)
        except ValueError as exc:
            result["error"] = f"ValueError: {exc}"
            self.last_result = result
            return result
        self._run(result["answer_type"], question, cameras, effort, result)
        if result["answer_type"] == "short" and result["answer"] and self._too_long(result["answer"]):
            result["answer"] = " ".join(result["answer"].split()[:self._max_answer_words()]) + " ..."
        self.log_info(f"HawkEye {question!r} -> {result['answer']!r} "
                      f"(confidence {result['confidence']:.2f}, {result['tool_calls']} tool calls)")
        self.log_info(self._usage_line(result))
        return result

    def _account_usage(self, messages, result):
        """Price this question's model responses and add them to ``usage_totals``.

        Each response is priced with genai-prices (``ModelResponse.cost()``) at
        Anthropic's first-party rates, which Microsoft Foundry also bills.
        ``input_tokens`` already includes cache reads and writes. Responses that
        cannot be priced are counted in tokens and in ``unpriced_responses``.
        Fills ``result["usage"]`` (this question) and ``result["usage_totals"]``
        (since the driver started).
        """
        from pydantic_ai import ModelResponse

        usage = {"cost_usd": 0.0, "unpriced_responses": 0, "input_tokens": 0, "cache_read_tokens": 0,
                 "cache_write_tokens": 0, "output_tokens": 0}
        for message in messages:
            if not isinstance(message, ModelResponse):
                continue
            for key in ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens"):
                usage[key] += int(getattr(message.usage, key, 0) or 0)
            try:
                usage["cost_usd"] += float(message.cost().total_price)
            except (LookupError, ValueError) as exc:
                usage["unpriced_responses"] += 1
                self.log_warning(f"HawkEye could not price a {message.model_name!r} response: {exc}")
        with self._usage_lock:
            self.usage_totals["queries"] += 1
            for key, value in usage.items():
                self.usage_totals[key] += value
            totals = dict(self.usage_totals)
        result["usage"], result["usage_totals"] = usage, totals

    @staticmethod
    def _usage_line(result):
        """One log line: this question's cost and tokens, then the totals since the driver started."""
        def describe(usage):
            tokens = usage["input_tokens"] + usage["output_tokens"]
            unpriced = (f", {usage['unpriced_responses']} unpriced response(s) not in USD"
                        if usage["unpriced_responses"] else "")
            return (f"${usage['cost_usd']:.4f}, {tokens:,} tokens ({usage['input_tokens']:,} in incl. "
                    f"{usage['cache_read_tokens']:,} cache read + {usage['cache_write_tokens']:,} cache write, "
                    f"{usage['output_tokens']:,} out){unpriced}")

        usage, totals = result.get("usage"), result.get("usage_totals")
        if usage is None or totals is None:
            return "HawkEye cost: unavailable"
        return (f"HawkEye cost: this query {describe(usage)}; total since start over {totals['queries']} "
                f"queries {describe(totals)}")

    def _run(self, task, question, cameras, effort, result):
        """Capture overviews, run the ``task`` agent and fill ``result`` in place.

        Any failure (camera, credentials, API, budget) is recorded as
        ``result["error"]`` rather than raised: a raised error would pause this
        server's queue, and callers gating hardware on the answer must treat
        "unverified" as "not confirmed".
        """
        from pydantic_ai import UsageLimits, capture_run_messages

        t0 = time.monotonic()
        session = _Session(frames=[])
        result.update(cameras=[], presets={}, model=self.config["model"],
                      timestamp=datetime.datetime.now().isoformat())
        messages = []
        try:
            result["cameras"] = self._select_cameras(question, cameras)
            session.presets = result["presets"] = self._question_presets(question)
            prompt = [f"Question: {question}"]
            ttl = str(self.config.get("question_cache_ttl") or "").strip()
            if ttl:
                from pydantic_ai.messages import CachePoint

                # Everything up to here (tools, instructions, question) is identical
                # for a repeated question; the frames after it always differ.
                prompt.append(CachePoint(ttl=ttl))
            for name in result["cameras"]:
                try:
                    img = self._grab(name, session.presets.get(name))
                except Exception as exc:
                    prompt.append(f"Camera {name!r} unavailable: {type(exc).__name__}: {exc}")
                    self.log_warning(f"HawkEye camera {name!r} unavailable: {exc}")
                    continue
                index = session.add(name, img)
                overview, stats = self._render(img)
                prompt += [f"Overview frame {index} ({self._camera_label(name, session.presets)}): "
                           f"{json.dumps(stats)}", overview]
            if not session.frames:
                raise RuntimeError(f"No frames from cameras {result['cameras']}.")
            # Captures the model responses even when the run fails, so their tokens are still counted.
            with capture_run_messages() as messages:
                run = self._build_agent(effort or None, task).run_sync(
                    prompt,
                    deps=session,
                    usage_limits=UsageLimits(request_limit=int(self.config["max_tool_calls"]) + 3,
                                             total_tokens_limit=int(self.config["max_total_tokens"])),
                )
            result.update(run.output.model_dump())
            usage = run.usage
            result.update(requests=usage.requests, input_tokens=usage.input_tokens,
                          output_tokens=usage.output_tokens,
                          cache_read_tokens=getattr(usage, "cache_read_tokens", None),
                          cache_write_tokens=getattr(usage, "cache_write_tokens", None))
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            self.log_error(f"HawkEye run failed: {result['error']}")
        result.update(tool_calls=session.tool_calls, frames=len(session.frames),
                      elapsed_s=round(time.monotonic() - t0, 1))
        self._account_usage(messages, result)

        if self.config.get("save_results", True) and session.frames:
            # _grab already replaced each camera's image with its newest frame.
            cameras_used = dict.fromkeys(name for name, _ in session.frames)
            result["snapshots"] = {name: str(self._snapshot_path(name)) for name in cameras_used}
            result["snapshot"] = next(iter(result["snapshots"].values()))
            text = json.dumps({"task": task, **result}, indent=2)
            try:
                self._replace_file(self._output_dir / "last_result.json",
                                   lambda tmp: pathlib.Path(tmp).write_text(text))
            except Exception as exc:
                self.log_warning(f"HawkEye could not save last_result.json: {exc}")
        self.last_result = result

    @Driver.queued(qb={
        "button_text": "Grid preview",
        "params": {"cameras": {"label": "Cameras (comma-separated, blank = all)", "type": "text", "default": ""}},
    })
    def preview(self, cameras="", **kwargs):
        """Save each camera's view with its coordinate grid (handy for writing ``camera_descriptions``)."""
        out = self._output_dir
        previews = {}
        for name in self._select_cameras("", cameras):
            try:
                image, stats = self._render(self._grab(name))
            except Exception as exc:
                previews[name] = {"error": f"{type(exc).__name__}: {exc}"}
                continue
            path = out / f"preview-{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}.jpg"
            path.write_bytes(image.data)
            previews[name] = {"preview": str(path), **stats}
        return previews

    @Driver.unqueued()
    def last(self, **kwargs):
        """Return the most recent ``ask`` result."""
        return self.last_result


_DEFAULT_CUSTOM_CONFIG = {
    "_classname": "AFL.automation.vision.HawkEyeDriver.HawkEyeDriver",
    "cameras": {
        "usb": {
            "_classname": "AFL.automation.vision.cameras.USBCamera",
            "camera_index": 0,  # OpenCV index, device path, stream URL, or a still-image file
            "warmup_delay": 1.5,
            "properties": {"CAP_PROP_BUFFERSIZE": 1, "CAP_PROP_AUTOFOCUS": 1},
        },
        "amcrest": {
            "_classname": "AFL.automation.vision.cameras.AmcrestNetworkCamera",
            # Set the real host/credentials in private configuration.
            "host": "",
            "username": "",
            "password": "",
        },
    },
    "overrides": {
        "model": "claude-opus-5-5",
        "effort": "medium",
        "max_tool_calls": 8,
        "camera_descriptions": {},
        "scene_description": (
            "Top-down/oblique view of an Opentrons OT-2 deck. Slots are numbered 1-11 in a 3-column grid: "
            "front row 1,2,3 (left->right), then 4,5,6, then 7,8,9, back row 10,11 and the fixed trash in "
            "position 12. Slot numbers are printed on the deck. Modules (e.g. temperature module) sit in a "
            "slot and hold an aluminium block or rack with vials."
        ),
    },
}
_DEFAULT_CUSTOM_PORT = 5097

if __name__ == "__main__":
    from AFL.automation.shared.launcher import *
