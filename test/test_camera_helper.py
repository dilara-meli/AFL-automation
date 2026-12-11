"""Shared camera contracts and helper behavior with injected transports only."""

import inspect
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from AFL.automation.vision import CameraHelper
from AFL.automation.vision.AmcrestNetworkCamera import AmcrestNetworkCamera
from AFL.automation.vision.USBWebcam import USBWebcam
from test.test_amcrest_network_camera import backend
from test.test_usb_webcam import FakeCV, FakeCamera


@pytest.fixture(params=["amcrest", "usb"])
def camera(request, backend):
    overrides = {"fps": 30, "max_recording_seconds": 0.1}
    if request.param == "amcrest":
        instance = AmcrestNetworkCamera(name="camera", overrides={
            **overrides, "host": "camera.example.invalid"})
    else:
        instance = USBWebcam(name="camera", camera=FakeCamera(), opencv=FakeCV(),
                             overrides={**overrides, "warmup_seconds": 0})
    yield instance
    instance.end()


def test_shared_public_session_contract(camera):
    assert list(inspect.signature(camera.start).parameters) == ["record", "use_motion_tracking"]
    assert list(inspect.signature(camera.end).parameters) == ["save_to_file"]
    capabilities = camera.get_camera_capabilities()
    assert capabilities["recording"] and capabilities["video_format"] == "mp4"
    result = camera.start(record=True)
    assert result == {"started": True, "recording": True, "max_recording_seconds": 0.1,
                      "use_motion_tracking": False}
    assert isinstance(camera._session, CameraHelper.CameraSession)
    assert isinstance(camera._session.recording, CameraHelper.VideoRecording)
    with pytest.raises(RuntimeError, match="end"):
        camera.start()
    with pytest.raises(ValueError, match="MP4"):
        camera.end(save_to_file="invalid.avi")
    result = camera.end(save_to_file="experiment.mp4")
    assert set(result) == {"started", "recording", "saved", "path", "frame_count",
                           "duration_seconds", "capped", "error"}
    assert result["saved"] and Path(result["path"]).is_file()
    assert result["duration_seconds"] == result["frame_count"] / 30
    assert not camera.get_camera_status()["connected"]
    assert camera.end() == {"started": False, "recording": False, "saved": False, "path": None}


def test_shared_capped_session_retains_clip_until_end(camera):
    camera.start(record=True)
    worker = camera._session.worker if isinstance(camera, AmcrestNetworkCamera) else camera._record_thread
    worker.join(1)
    assert not worker.is_alive()
    assert camera.get_camera_status()["pending_finalization"]
    with pytest.raises(RuntimeError, match="end"):
        camera.start(record=True)
    result = camera.end()
    assert result["saved"] and result["capped"] and result["duration_seconds"] <= 0.1


def test_shared_recording_rejects_changed_dimensions_and_saves_partial(camera, monkeypatch):
    camera.config["max_recording_seconds"] = 10
    camera.start(record=True)
    capture = camera._session.capture if isinstance(camera, AmcrestNetworkCamera) else camera.camera
    monkeypatch.setattr(capture, "read", lambda: (True, np.zeros((48, 64, 3), dtype=np.uint8)))
    worker = camera._session.worker if isinstance(camera, AmcrestNetworkCamera) else camera._record_thread
    worker.join(1)
    assert not worker.is_alive()
    result = camera.end()
    assert result["saved"] and "dimensions changed" in result["error"]


def test_shared_nonrecording_session_keeps_latest(camera):
    latest = camera.path / "camera_latest.mp4"
    latest.write_bytes(b"previous")
    camera.start()
    with pytest.raises(ValueError, match="no recording"):
        camera.end(save_to_file="unused.mp4")
    assert not camera.end()["saved"]
    assert latest.read_bytes() == b"previous"


def test_recording_accounting_and_idempotent_finalization(tmp_path, monkeypatch):
    cv = FakeCV()
    codecs = []
    monkeypatch.setattr(cv, "VideoWriter_fourcc", lambda *codec: codecs.append(codec) or 0)
    frame = np.zeros((24, 32, 3), dtype=np.uint8)
    recording = CameraHelper.VideoRecording.open(cv, tmp_path, "camera", frame, 30)
    assert codecs == [("m", "p", "4", "v")]
    recording.write(frame)
    with pytest.raises(CameraHelper.FrameSizeChanged):
        recording.write(np.zeros((48, 64, 3), dtype=np.uint8))
    assert recording.frame_count == 2 and recording.duration_seconds == 2 / 30
    releases = []
    monkeypatch.setattr(recording.writer, "release", lambda: releases.append(True))
    recording.finalize()
    recording.finalize()
    assert len(releases) == 1
    assert recording.partial.is_file()
    destination = tmp_path / "saved.mp4"
    recording.save(destination)
    recording.finalize()
    assert len(releases) == 1 and destination.is_file() and not recording.partial.exists()


def test_recording_enforces_elapsed_and_encoded_limits(tmp_path, monkeypatch):
    clock = SimpleNamespace(value=0.0)
    monkeypatch.setattr(CameraHelper, "time", SimpleNamespace(monotonic=lambda: clock.value))
    frame = np.zeros((24, 32, 3), dtype=np.uint8)
    recordings = []
    try:
        for maximum in (0.2, 0.3):
            recordings.append(CameraHelper.VideoRecording.open(FakeCV(), tmp_path, "camera", frame, 10, maximum))
        encoded, elapsed = recordings
        encoded.write(frame)
        assert encoded.reached_limit() and encoded.duration_seconds == 0.2
        assert not elapsed.reached_limit()
        clock.value = 0.3
        assert elapsed.reached_limit() and elapsed.frame_count == 1
        assert elapsed.wait_timeout(5) == 0
    finally:
        for recording in recordings:
            recording.finalize()
            recording.cleanup()


def test_worker_stop_notifies_after_signalling_and_can_repeat():
    stop = threading.Event()
    worker = threading.Thread(target=stop.wait)
    worker.start()
    notifications = []
    CameraHelper.stop_worker(worker, stop, 1, "still running",
                             notify=lambda: notifications.append(stop.is_set()))
    assert notifications == [True] and not worker.is_alive()
    CameraHelper.stop_worker(worker, stop, 1, "still running")
    # Failed startup can leave a Thread object that was never started.
    CameraHelper.CameraSession(worker=threading.Thread(target=lambda: None)).stop(1, "still running")


def test_worker_timeout_keeps_session_available_for_retry():
    blocked = threading.Event()
    session = CameraHelper.CameraSession(worker=threading.Thread(target=blocked.wait))
    session.worker.start()
    try:
        with pytest.raises(RuntimeError, match="still running"):
            session.stop(0.01, "still running")
        assert session.stop_event.is_set() and session.worker.is_alive()
        blocked.set()
        session.stop(1, "still running")
        assert not session.connected
    finally:
        blocked.set()
        session.worker.join(1)


@pytest.mark.parametrize("value", [None, "invalid", 0, -1, float("nan"), float("inf")])
def test_invalid_recording_settings_are_rejected(value):
    with pytest.raises(ValueError, match="fps"):
        CameraHelper.recording_settings(value, 1)
    with pytest.raises(ValueError, match="max_recording_seconds"):
        CameraHelper.recording_settings(30, value, allow_unlimited=False)
