import importlib
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from AFL.automation.vision.AmcrestNetworkCamera import AmcrestNetworkCamera


camera_module = importlib.import_module("AFL.automation.vision.AmcrestNetworkCamera")
recording_module = importlib.import_module("AFL.automation.vision.CameraHelper")


class FakeCapture:
    def __init__(self, fps=30, opened=True, disconnect_after=None, delay=0.001):
        self.fps = fps
        self.opened = opened
        self.disconnect_after = disconnect_after
        self.delay = delay
        self.read_count = 0
        self.released = False

    def isOpened(self):
        return self.opened

    def read(self):
        self.read_count += 1
        if self.read_count > 1:
            threading.Event().wait(self.delay)
        if self.disconnect_after is not None and self.read_count > self.disconnect_after:
            return False, None
        return True, np.full((24, 32, 3), self.read_count % 255, dtype=np.uint8)

    def get(self, property_id):
        return self.fps

    def release(self):
        self.released = True


class FakeWriter:
    def __init__(self, path, identifier, opened=True):
        self.path = Path(path)
        self.opened = opened
        self.released = False
        self.frame_count = 0
        self.path.write_bytes(f"video-{identifier}".encode())

    def isOpened(self):
        return self.opened

    def write(self, frame):
        self.frame_count += 1

    def release(self):
        self.released = True
        with self.path.open("ab") as stream:
            stream.write(b"-finalized")


@pytest.fixture
def backend(monkeypatch):
    captures = []
    writers = []
    settings = {"fps": 30, "opened": True, "disconnect_after": None, "delay": 0.001}
    calls = []
    tracking = SimpleNamespace(enabled=True, writes=[], calls=[], clients=[], supported=True, fail_writes=0)

    class FakeHTTPClient:
        def __init__(self):
            self.closed = False
            tracking.clients.append(self)

        def get(self, url, params, timeout):
            tracking.calls.append((url, dict(params), timeout))
            if params["action"] == "getConfig":
                text = (
                    "\n".join(f"table.LeSmartTrack[{index}].Enable={str(tracking.enabled).lower()}" for index in range(2))
                    if tracking.supported else "Error"
                )
            else:
                key = next(key for key in params if key != "action")
                tracking.enabled = params[key] == "true"
                tracking.writes.append(tracking.enabled)
                if tracking.fail_writes:
                    tracking.fail_writes -= 1
                    raise camera_module.requests.Timeout("Camera did not acknowledge the write")
                text = "OK\n"
            return SimpleNamespace(text=text, raise_for_status=lambda: None)

        def close(self):
            self.closed = True

    monkeypatch.setattr(camera_module.requests, "Session", FakeHTTPClient)

    def video_capture(url, backend_id, parameters):
        calls.append((url, backend_id, parameters))
        capture = FakeCapture(**settings)
        captures.append(capture)
        return capture

    def video_writer(path, codec, fps, size):
        writer = FakeWriter(path, len(writers))
        writers.append(writer)
        return writer

    module = SimpleNamespace(
        VideoCapture=video_capture,
        VideoWriter=video_writer,
        VideoWriter_fourcc=lambda *characters: "".join(characters),
        CAP_FFMPEG=1900,
        CAP_PROP_OPEN_TIMEOUT_MSEC=53,
        CAP_PROP_READ_TIMEOUT_MSEC=54,
        CAP_PROP_FPS=5,
    )
    monkeypatch.setattr(camera_module.lazy, "load", lambda *args, **kwargs: module)
    return SimpleNamespace(module=module, captures=captures, writers=writers, settings=settings, calls=calls, tracking=tracking)


@pytest.fixture
def driver(backend):
    instance = AmcrestNetworkCamera(overrides={"host": "camera.example.invalid"})
    yield instance
    if instance._session is not None:
        instance.end()


def test_default_start_does_not_record_or_replace_latest(driver, backend):
    latest = driver.path / "AmcrestNetworkCamera_latest.mp4"
    latest.write_bytes(b"previous recording")

    assert driver.start() == {
        "started": True, "recording": False, "max_recording_seconds": None, "use_motion_tracking": False,
    }
    result = driver.end()

    assert result["saved"] is False
    assert result["path"] is None
    assert not backend.writers
    assert backend.captures[0].released
    assert latest.read_bytes() == b"previous recording"
    assert not list(driver.path.glob("amcrest-*"))


def test_default_end_overwrites_latest_with_finalized_recording(driver, backend):
    latest = driver.path / "AmcrestNetworkCamera_latest.mp4"
    for identifier in range(2):
        driver.start(record=True)
        result = driver.end()

        assert result["saved"] is True
        assert result["path"] == str(latest)
        assert result["frame_count"] >= 1
        assert latest.read_bytes() == f"video-{identifier}-finalized".encode()
        assert backend.captures[identifier].released
        assert backend.writers[identifier].released
        assert not list(driver.path.glob("amcrest-*"))


@pytest.mark.parametrize("absolute", [False, True])
def test_explicit_mp4_destination(driver, tmp_path, absolute):
    latest = driver.path / "AmcrestNetworkCamera_latest.mp4"
    latest.write_bytes(b"previous recording")
    supplied = tmp_path / "captures" / "experiment.mp4" if absolute else Path("captures/experiment.mp4")
    expected = supplied if absolute else driver.path / supplied

    driver.start(record=True)
    result = driver.end(save_to_file=supplied)

    assert result["path"] == str(expected)
    assert expected.read_bytes().endswith(b"-finalized")
    assert latest.read_bytes() == b"previous recording"


def test_duration_cap_limits_playback_and_releases_camera(driver, backend):
    driver.config["max_recording_seconds"] = 0.1
    driver.start(record=True)
    session = driver._session
    session.worker.join(timeout=1)
    assert not session.worker.is_alive()
    assert backend.captures[0].released
    assert backend.writers[0].released

    result = driver.end()
    assert result["capped"] is True
    assert result["frame_count"] == 3
    assert result["duration_seconds"] <= 0.1


def test_duration_cap_also_limits_wall_clock_time(driver, backend):
    backend.settings.update(fps=1000, delay=0.02)
    driver.config["fps"] = 1000
    driver.config["max_recording_seconds"] = 0.08
    began = time.monotonic()
    driver.start(record=True)
    driver._session.worker.join(timeout=1)

    result = driver.end()
    assert result["capped"] is True
    assert result["frame_count"] < 80
    assert time.monotonic() - began < 1


@pytest.mark.parametrize("fps", [0, -1, float("nan"), float("inf"), 100])
def test_misreported_stream_frame_rate_uses_configured_fps(driver, backend, fps):
    backend.settings["fps"] = fps
    driver.config["fps"] = 12
    driver.start(record=True)
    assert driver._session.recording.fps == 12
    assert driver.end()["saved"] is True


@pytest.mark.parametrize("fps", [0, -1, float("nan"), float("inf")])
def test_invalid_recording_frame_rate_is_rejected(driver, backend, fps):
    driver.config["fps"] = fps
    with pytest.raises(ValueError, match="fps"):
        driver.start(record=True)
    assert not backend.captures


@pytest.mark.parametrize("seconds", [0, -1, float("nan"), float("inf")])
def test_invalid_recording_cap_is_rejected_before_opening_camera(driver, backend, seconds):
    driver.config["max_recording_seconds"] = seconds
    with pytest.raises(ValueError, match="max_recording_seconds"):
        driver.start(record=True)
    assert not backend.captures


def test_authenticated_url_escapes_credentials_and_uses_timeouts(driver, backend):
    driver.config.update({"username": "operator@example", "password": "secret:/@?#", "channel": 2, "subtype": 1})
    driver.start()

    url, backend_id, parameters = backend.calls[0]
    assert url == (
        "rtsp://operator%40example:secret%3A%2F%40%3F%23@camera.example.invalid:554/"
        "cam/realmonitor?channel=2&subtype=1"
    )
    assert backend_id == backend.module.CAP_FFMPEG
    assert parameters == [53, 10000, 54, 3000]


@pytest.mark.parametrize("opened,disconnect_after", [(False, None), (True, 0)])
def test_camera_open_failure_releases_resources(driver, backend, opened, disconnect_after):
    backend.settings.update(opened=opened, disconnect_after=disconnect_after)
    with pytest.raises(RuntimeError, match="Unable to read the camera"):
        driver.start(record=True)
    assert backend.captures[0].released
    assert driver._session is None
    assert not list(driver.path.glob("amcrest-*"))


def test_backend_error_does_not_expose_credentials(driver, backend):
    driver.config.update({"username": "private-user", "password": "private-password"})

    def fail(url, *args):
        raise RuntimeError(f"Failed to open {url}")

    backend.module.VideoCapture = fail
    with pytest.raises(RuntimeError) as error:
        driver.start()
    assert "private-user" not in str(error.value)
    assert "private-password" not in str(error.value)
    assert error.value.__suppress_context__


def test_duplicate_start_requires_end(driver):
    driver.start(record=True)
    with pytest.raises(RuntimeError, match="Call end"):
        driver.start(record=True)
    assert driver.end()["saved"] is True


def test_invalid_output_suffix_can_be_corrected(driver):
    driver.start(record=True)
    with pytest.raises(ValueError, match="MP4 filename"):
        driver.end(save_to_file="experiment.avi")
    assert driver.end(save_to_file="experiment.mp4")["saved"] is True


def test_explicit_save_requires_recording(driver):
    driver.start()
    with pytest.raises(ValueError, match=r"start\(record=True\)"):
        driver.end(save_to_file="experiment.mp4")
    assert driver.end()["saved"] is False


def test_stream_loss_saves_partial_clip_and_reports_error(driver, backend):
    backend.settings["disconnect_after"] = 2
    driver.start(record=True)
    driver._session.worker.join(timeout=1)

    result = driver.end()
    assert result["saved"] is True
    assert result["frame_count"] == 2
    assert result["error"] == "Camera stream ended or timed out."
    assert backend.captures[0].released


def test_failed_save_preserves_previous_clip_and_allows_retry(driver, monkeypatch):
    latest = driver.path / "AmcrestNetworkCamera_latest.mp4"
    latest.write_bytes(b"previous recording")
    original_copy = recording_module.shutil.copyfile

    def fail_copy(source, destination):
        Path(destination).write_bytes(b"incomplete copy")
        raise OSError("Destination is full")

    driver.start(record=True)
    monkeypatch.setattr(recording_module.shutil, "copyfile", fail_copy)
    with pytest.raises(OSError, match="Destination is full"):
        driver.end()

    assert latest.read_bytes() == b"previous recording"
    assert not list(driver.path.glob(".afl-video-*.mp4"))
    assert driver._session is not None
    assert not driver._session.worker.is_alive()
    monkeypatch.setattr(recording_module.shutil, "copyfile", original_copy)
    assert driver.end(save_to_file="retry.mp4")["saved"] is True


def test_end_without_session_is_safe(driver):
    assert driver.end() == {"started": False, "recording": False, "saved": False, "path": None}


def test_default_disables_tracking_for_session_and_restores_previous_setting(driver, backend):
    driver.start()
    assert backend.tracking.enabled is False
    assert backend.tracking.writes == [False]

    driver.end()
    assert backend.tracking.enabled is True
    assert backend.tracking.writes == [False, True]
    assert all(client.closed for client in backend.tracking.clients)


@pytest.mark.parametrize("record", [False, True])
def test_motion_tracking_opt_in_works_with_or_without_recording(driver, backend, record):
    backend.tracking.enabled = False
    result = driver.start(record=record, use_motion_tracking=True)
    assert result["use_motion_tracking"] is True
    assert backend.tracking.enabled is True

    driver.end()
    assert backend.tracking.enabled is False
    assert backend.tracking.writes == [True, False]


@pytest.mark.parametrize("enabled", [False, True])
def test_tracking_already_in_requested_mode_does_not_rewrite_settings(driver, backend, enabled):
    backend.tracking.enabled = enabled
    driver.start(use_motion_tracking=enabled)
    driver.end()
    assert backend.tracking.enabled is enabled
    assert backend.tracking.writes == []


@pytest.mark.parametrize("value", ["True", "False", None, 0, 1])
def test_tracking_flag_requires_boolean(driver, backend, value):
    with pytest.raises(ValueError, match="use_motion_tracking must be a boolean"):
        driver.start(use_motion_tracking=value)
    assert not backend.captures
    assert not backend.tracking.calls


def test_recording_cap_restores_tracking_before_end(driver, backend):
    backend.tracking.enabled = False
    driver.config["max_recording_seconds"] = 0.1
    driver.start(record=True, use_motion_tracking=True)
    driver._session.worker.join(timeout=1)

    assert not driver._session.worker.is_alive()
    assert backend.tracking.enabled is False
    assert driver.end()["saved"] is True


def test_tracking_is_restored_after_stream_disconnect(driver, backend):
    backend.tracking.enabled = False
    backend.settings["disconnect_after"] = 2
    driver.start(record=True, use_motion_tracking=True)
    driver._session.worker.join(timeout=1)

    assert backend.tracking.enabled is False
    assert driver.end()["error"] == "Camera stream ended or timed out."


def test_missing_tracking_capability_fails_without_camera_changes(driver, backend):
    backend.tracking.supported = False
    with pytest.raises(RuntimeError, match="does not expose"):
        driver.start(use_motion_tracking=True)
    assert backend.captures[0].released
    assert not backend.tracking.writes
    assert all(client.closed for client in backend.tracking.clients)


def test_timed_out_tracking_write_rolls_back_even_if_camera_applied_it(driver, backend):
    backend.tracking.enabled = False
    backend.tracking.fail_writes = 1
    with pytest.raises(RuntimeError, match="Unable to control"):
        driver.start(use_motion_tracking=True)

    assert backend.tracking.enabled is False
    assert backend.tracking.writes == [True, False]
    assert backend.captures[0].released
    assert driver._session is None


def test_failed_startup_restoration_can_be_retried_with_end(driver, backend):
    backend.tracking.enabled = False
    backend.tracking.fail_writes = 2
    with pytest.raises(RuntimeError, match="retry end"):
        driver.start(use_motion_tracking=True)

    assert driver._session is not None
    assert driver._session.motion_tracking.restore_pending
    assert backend.captures[0].released
    result = driver.end()
    assert result["saved"] is False
    assert backend.tracking.enabled is False
    assert driver._session is None


def test_failed_end_restoration_preserves_recording_for_retry(driver, backend):
    backend.tracking.enabled = False
    driver.start(record=True, use_motion_tracking=True)
    backend.tracking.fail_writes = 2
    with pytest.raises(RuntimeError, match="Unable to control"):
        driver.end()

    assert driver._session is not None
    assert not driver._session.worker.is_alive()
    result = driver.end()
    assert result["saved"] is True
    assert result["error"] is None
    assert backend.tracking.enabled is False


def test_tracking_http_scheme_and_port_are_configurable(driver, backend):
    driver.config.update({"http_scheme": "https", "http_port": 443})
    driver.start(use_motion_tracking=True)
    assert backend.tracking.calls[0][0] == "https://camera.example.invalid:443/cgi-bin/configManager.cgi"


def test_mp4_is_decodable_with_real_opencv(driver, backend):
    cv2 = pytest.importorskip("cv2")
    backend.module.VideoWriter = cv2.VideoWriter
    backend.module.VideoWriter_fourcc = cv2.VideoWriter_fourcc
    driver.config["max_recording_seconds"] = 0.1
    driver.start(record=True)
    driver._session.worker.join(timeout=1)
    result = driver.end()

    capture = cv2.VideoCapture(result["path"])
    try:
        assert capture.isOpened()
        assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 3
        assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(30)
        ok, frame = capture.read()
        assert ok
        assert frame.shape == (24, 32, 3)
    finally:
        capture.release()
