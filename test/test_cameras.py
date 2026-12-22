import importlib
import os
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from AFL.automation.vision.cameras import AmcrestNetworkCamera, Camera, USBCamera


camera_module = importlib.import_module("AFL.automation.vision.cameras")


class FakeCapture:
    def __init__(self, fps=30, opened=True, disconnect_after=None, delay=0.001, shape=(24, 32, 3), value=None):
        self.fps = fps
        self.opened = opened
        self.disconnect_after = disconnect_after
        self.delay = delay
        self.shape = shape
        self.value = value
        self.read_count = 0
        self.released = False
        self.properties = {}

    def isOpened(self):
        return self.opened

    def read(self):
        self.read_count += 1
        if self.read_count > 1:
            threading.Event().wait(self.delay)
        if self.disconnect_after is not None and self.read_count > self.disconnect_after:
            return False, None
        value = self.read_count % 255 if self.value is None else self.value
        return True, np.full(self.shape, value, dtype=np.uint8)

    def get(self, property_id):
        return self.fps

    def set(self, property_id, value):
        self.properties[property_id] = value
        return True

    def release(self):
        self.released = True


class FakeWriter:
    def __init__(self, path, identifier, size, opened=True):
        from pathlib import Path

        self.path = Path(path)
        self.size = size
        self.opened = opened
        self.released = False
        self.frame_count = 0
        self.frames = []
        self.path.write_bytes(f"video-{identifier}".encode())

    def isOpened(self):
        return self.opened

    def write(self, frame):
        self.frame_count += 1
        if len(self.frames) < 5:
            self.frames.append(frame.copy())

    def release(self):
        self.released = True
        with self.path.open("ab") as stream:
            stream.write(b"-finalized")


class FakeCV2(SimpleNamespace):
    """Fake OpenCV capture/writer; everything else comes from real OpenCV when installed."""

    def __getattr__(self, name):
        cv2 = pytest.importorskip("cv2")
        return getattr(cv2, name)


@pytest.fixture
def backend(monkeypatch):
    captures = []
    writers = []
    settings = {"fps": 30, "opened": True, "disconnect_after": None, "delay": 0.001}
    calls = []
    tracking = SimpleNamespace(enabled=True, writes=[], calls=[], clients=[], supported=True, fail_writes=0,
                               ptz=[], position="0", move_polls=2, moving_left=0, reject_preset=False,
                               enabled_during_move=[])

    class FakeHTTPClient:
        def __init__(self):
            self.closed = False
            tracking.clients.append(self)

        def get(self, url, params, timeout):
            if url.endswith("/ptz.cgi"):
                tracking.ptz.append(dict(params))
                if params["action"] == "start":
                    tracking.enabled_during_move.append(tracking.enabled)
                    tracking.position, tracking.moving_left = str(params["arg2"]), tracking.move_polls
                    text = "Error" if tracking.reject_preset else "OK\n"
                else:
                    moving = tracking.moving_left > 0
                    tracking.moving_left -= 1
                    text = (f"status.Postion[0]={tracking.position}.{tracking.moving_left if moving else 0}\n"
                            f"status.MoveStatus={'Moving' if moving else 'Idle'}\n")
                return SimpleNamespace(text=text, raise_for_status=lambda: None)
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

    def video_capture(source, *args):
        calls.append((source, *args))
        capture = FakeCapture(**settings)
        captures.append(capture)
        return capture

    def video_writer(path, codec, fps, size):
        writer = FakeWriter(path, len(writers), size)
        writer.fps = fps
        writers.append(writer)
        return writer

    module = FakeCV2(
        VideoCapture=video_capture,
        VideoWriter=video_writer,
        VideoWriter_fourcc=lambda *characters: "".join(characters),
        CAP_FFMPEG=1900,
        CAP_PROP_OPEN_TIMEOUT_MSEC=53,
        CAP_PROP_READ_TIMEOUT_MSEC=54,
        CAP_PROP_FPS=5,
        CAP_PROP_BUFFERSIZE=38,
    )
    # lazy_loader is one shared module, so this also covers the drivers' OpenCV.
    monkeypatch.setattr(camera_module.lazy, "load", lambda *args, **kwargs: module)
    return SimpleNamespace(module=module, captures=captures, writers=writers, settings=settings, calls=calls,
                           tracking=tracking)


def amcrest(**kwargs):
    settings = {"host": "camera.example.invalid", "preset_poll_seconds": 0.001, "preset_settle_seconds": 0,
                "preset_move_timeout_seconds": 2}
    settings.update(kwargs)
    return AmcrestNetworkCamera(**settings)


@pytest.fixture
def camera(backend):
    return amcrest()


# ------------------------------------------------------------------ Amcrest
def test_construction_does_not_connect(backend):
    amcrest()
    assert not backend.captures and not backend.tracking.clients


def test_repr_hides_credentials():
    text = repr(AmcrestNetworkCamera(host="camera.example.invalid", username="private-user",
                                     password="private-password"))
    assert "private-user" not in text and "private-password" not in text


def test_authenticated_url_escapes_credentials_and_uses_timeouts(backend):
    camera = amcrest(username="operator@example", password="secret:/@?#", channel=2, subtype=1)
    capture = camera.open_stream()

    url, backend_id, parameters = backend.calls[0]
    assert url == (
        "rtsp://operator%40example:secret%3A%2F%40%3F%23@camera.example.invalid:554/"
        "cam/realmonitor?channel=2&subtype=1"
    )
    assert backend_id == backend.module.CAP_FFMPEG
    assert parameters == [53, 10000, 54, 3000]
    assert capture is backend.captures[0] and not capture.released


def _record_ffmpeg_options(backend):
    seen = []
    open_capture = backend.module.VideoCapture

    def video_capture(source, *args):
        seen.append(os.environ.get(camera_module.FFMPEG_CAPTURE_OPTIONS_ENV))
        return open_capture(source, *args)

    backend.module.VideoCapture = video_capture
    return seen


def test_rtsp_uses_tcp_only_while_opening(backend, monkeypatch):
    monkeypatch.delenv(camera_module.FFMPEG_CAPTURE_OPTIONS_ENV, raising=False)
    seen = _record_ffmpeg_options(backend)
    amcrest().open_stream()
    assert seen == ["rtsp_transport;tcp"]
    assert camera_module.FFMPEG_CAPTURE_OPTIONS_ENV not in os.environ


def test_rtsp_transport_keeps_user_ffmpeg_options(backend, monkeypatch):
    monkeypatch.setenv(camera_module.FFMPEG_CAPTURE_OPTIONS_ENV, "stimeout;5000000")
    seen = _record_ffmpeg_options(backend)
    amcrest(rtsp_transport="UDP").read_frame()
    assert seen == ["rtsp_transport;udp|stimeout;5000000"]
    assert os.environ[camera_module.FFMPEG_CAPTURE_OPTIONS_ENV] == "stimeout;5000000"


def test_user_rtsp_transport_takes_precedence(backend, monkeypatch):
    monkeypatch.setenv(camera_module.FFMPEG_CAPTURE_OPTIONS_ENV, "rtsp_transport;udp")
    seen = _record_ffmpeg_options(backend)
    amcrest().read_frame()
    assert seen == ["rtsp_transport;udp"]


def test_invalid_rtsp_transport_is_rejected():
    with pytest.raises(ValueError, match="rtsp_transport"):
        amcrest(rtsp_transport="http")


@pytest.mark.parametrize("host", ["", "http://camera", "camera/path", "user@camera"])
def test_invalid_host_is_rejected_before_connecting(backend, host):
    with pytest.raises(ValueError, match="host"):
        amcrest(host=host).open_stream()
    assert not backend.captures


def test_open_stream_failure_releases_capture(camera, backend):
    backend.settings["opened"] = False
    with pytest.raises(RuntimeError, match="Unable to read the camera"):
        camera.open_stream()
    assert backend.captures[0].released


def test_backend_error_does_not_expose_credentials(backend):
    camera = amcrest(username="private-user", password="private-password")

    def fail(url, *args):
        raise RuntimeError(f"Failed to open {url}")

    backend.module.VideoCapture = fail
    with pytest.raises(RuntimeError) as error:
        camera.read_frame()
    assert "private-user" not in str(error.value)
    assert "private-password" not in str(error.value)
    assert error.value.__suppress_context__


def test_read_timeout_seconds_follows_read_timeout_ms():
    assert amcrest(read_timeout_ms=2500).read_timeout_seconds == 2.5


def test_read_frame_opens_and_releases_a_short_lived_stream(camera, backend):
    frame = camera.read_frame()

    assert frame.shape == (24, 32, 3)
    assert len(backend.captures) == 1
    assert backend.captures[0].released


@pytest.mark.parametrize("opened,disconnect_after", [(False, None), (True, 0)])
def test_read_frame_hides_backend_errors(camera, backend, opened, disconnect_after):
    backend.settings.update(opened=opened, disconnect_after=disconnect_after)

    with pytest.raises(RuntimeError, match="Unable to read the camera"):
        camera.read_frame()
    assert backend.captures[0].released


def test_read_frame_from_preset_pauses_tracking_moves_and_restores(camera, backend):
    frame = camera.read_frame(preset_location=2)

    assert frame.shape == (24, 32, 3)
    goto = backend.tracking.ptz[0]
    assert goto["action"] == "start" and goto["code"] == "GotoPreset" and goto["arg2"] == 2
    assert goto["channel"] == 1
    assert backend.tracking.enabled_during_move == [False]  # tracking paused while moving
    statuses = [call for call in backend.tracking.ptz if call["action"] == "getStatus"]
    assert len(statuses) >= backend.tracking.move_polls + 2  # waited out the move, then a steady position
    assert backend.tracking.enabled is True  # restored
    assert backend.tracking.writes == [False, True]
    assert backend.captures[0].released


def test_read_frame_uses_configured_preset(backend):
    amcrest(preset_location="7").read_frame()

    assert backend.tracking.ptz[0]["arg2"] == 7


def test_read_frame_explicit_preset_overrides_configured(backend):
    amcrest(preset_location=7).read_frame(3)

    assert backend.tracking.ptz[0]["arg2"] == 3


@pytest.mark.parametrize("preset", [0, 26, -1, 2.5, True, "two", "1.5"])
def test_read_frame_rejects_invalid_presets(camera, backend, preset):
    with pytest.raises(ValueError, match="1 to 25"):
        camera.read_frame(preset)
    assert not backend.tracking.ptz and not backend.captures


@pytest.mark.parametrize("preset", [0, 26, "two"])
def test_invalid_configured_preset_is_rejected_at_construction(preset):
    with pytest.raises(ValueError, match="1 to 25"):
        amcrest(preset_location=preset)


def test_read_frame_rejected_preset_restores_tracking(camera, backend):
    backend.tracking.reject_preset = True

    with pytest.raises(RuntimeError, match="preset 2"):
        camera.read_frame(2)
    assert backend.tracking.enabled is True
    assert not backend.captures


def test_read_frame_preset_move_timeout_restores_tracking(backend):
    backend.tracking.move_polls = 10**9

    with pytest.raises(RuntimeError, match="did not settle"):
        amcrest(preset_move_timeout_seconds=0.05).read_frame(2)
    assert backend.tracking.enabled is True


def test_motion_tracking_control_applies_and_restores(camera, backend):
    assert camera.supports_motion_tracking
    control = camera.motion_tracking_control()
    control.apply(False)
    assert backend.tracking.enabled is False and control.restore_pending

    control.restore()
    assert backend.tracking.enabled is True
    assert backend.tracking.writes == [False, True]
    assert all(client.closed for client in backend.tracking.clients)


def test_motion_tracking_control_requires_camera_support(camera, backend):
    backend.tracking.supported = False
    with pytest.raises(RuntimeError, match="does not expose"):
        camera.motion_tracking_control()
    assert all(client.closed for client in backend.tracking.clients)


def test_tracking_http_scheme_and_port_are_configurable(backend):
    amcrest(http_scheme="https", http_port=443).motion_tracking_control()
    assert backend.tracking.calls[0][0] == "https://camera.example.invalid:443/cgi-bin/configManager.cgi"


# ---------------------------------------------------------------------- USB
@pytest.mark.parametrize("enabled", [False, True])
def test_open_stream_applies_the_configured_tracking_and_leaves_it(backend, enabled):
    backend.tracking.enabled = not enabled
    capture = amcrest(motion_tracking=enabled).open_stream()
    capture.release()
    assert backend.tracking.enabled is enabled
    assert backend.tracking.writes == [enabled]
    assert not backend.tracking.ptz
    assert all(client.closed for client in backend.tracking.clients)


def test_open_stream_tracking_defaults_off(backend):
    backend.tracking.enabled = True
    amcrest().open_stream().release()
    assert backend.tracking.enabled is False


def test_open_stream_pins_a_preset_camera_with_tracking_off(backend):
    backend.tracking.enabled = True
    amcrest(preset_location=3).open_stream().release()
    assert backend.tracking.enabled is False
    assert [call["arg2"] for call in backend.tracking.ptz if call.get("code") == "GotoPreset"] == [3]


def test_read_frame_does_not_change_tracking(backend):
    backend.tracking.enabled = True
    amcrest(motion_tracking=False).read_frame()
    assert backend.tracking.enabled is True and not backend.tracking.writes


@pytest.mark.parametrize("value", ["true", 1, None])
def test_motion_tracking_must_be_boolean(value):
    with pytest.raises(ValueError, match="motion_tracking must be a boolean"):
        amcrest(motion_tracking=value)


def test_motion_tracking_cannot_be_combined_with_a_preset():
    with pytest.raises(ValueError, match="cannot be combined with preset_location"):
        amcrest(motion_tracking=True, preset_location=3)


def test_usb_camera_has_no_motion_tracking():
    camera = USBCamera()
    assert isinstance(camera, Camera)
    assert not camera.supports_motion_tracking and camera.motion_tracking_control() is None


def test_usb_open_stream_applies_properties(backend):
    capture = USBCamera(camera_index="2", properties={"CAP_PROP_BUFFERSIZE": 1}).open_stream()

    assert backend.calls[0] == (2,)
    assert capture.properties == {38: 1}


def test_usb_open_failure_releases_capture(backend):
    backend.settings["opened"] = False
    with pytest.raises(RuntimeError, match="Could not open camera"):
        USBCamera(camera_index=3).read_frame()
    assert backend.captures[0].released


def test_usb_read_frame_drains_warmup_and_releases(backend):
    frame = USBCamera(camera_index=0, warmup_delay=0.01).read_frame()

    assert frame.shape == (24, 32, 3)
    assert backend.captures[0].read_count > 1
    assert backend.captures[0].released


def test_usb_still_image_file(tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "deck.png"
    cv2.imwrite(str(path), np.full((10, 20, 3), 77, dtype=np.uint8))
    camera = USBCamera(camera_index=str(path))

    assert camera.read_frame().shape == (10, 20, 3)
    stream = camera.open_stream()
    ok, frame = stream.read()
    assert ok and int(frame[0, 0, 0]) == 77
    stream.release()


# ------------------------------------------------- sharing between drivers
def _owner_publishing(capture, stop):
    """Read an owned stream like a telecast feed worker until stopped."""
    while not stop.is_set():
        capture.read()


def test_usb_read_frame_uses_frames_shared_by_an_open_stream(backend):
    pytest.importorskip("cv2")  # Shared frames are written and read with real OpenCV.
    owner = USBCamera(camera_index=0).open_stream()  # e.g. a telecast recording
    stop = threading.Event()
    worker = threading.Thread(target=_owner_publishing, args=(owner, stop))
    worker.start()
    try:
        frame = USBCamera(camera_index="/dev/video0", warmup_delay=0.01).read_frame()  # e.g. HawkEye
    finally:
        stop.set()
        worker.join()
        owner.release()
    assert frame.shape == (24, 32, 3)
    assert len(backend.captures) == 1  # The busy device was never opened a second time.
    # Once the stream is released the device is free and opened directly again.
    USBCamera(camera_index=0, warmup_delay=0.01).read_frame()
    assert len(backend.captures) == 2 and backend.captures[1].released


def test_usb_read_frame_ignores_frames_published_before_the_request(backend, monkeypatch):
    lock = camera_module.CameraLock("usb:/dev/video0")
    lock.publish(np.zeros((4, 4, 3), dtype=np.uint8))
    assert lock.acquire(timeout=0)
    try:
        with pytest.raises(RuntimeError, match="shared no new frame"):
            USBCamera(camera_index=0, lock_timeout_seconds=0.2).read_frame()
    finally:
        lock.release()
    assert not backend.captures


def test_usb_open_stream_waits_for_a_read_in_progress(backend):
    lock = camera_module.CameraLock("usb:/dev/video0")
    assert lock.acquire(timeout=0)
    with pytest.raises(RuntimeError, match="kept it busy"):
        USBCamera(camera_index=0, lock_timeout_seconds=0.1).open_stream()
    threading.Timer(0.1, lock.release).start()
    capture = USBCamera(camera_index=0, lock_timeout_seconds=5).open_stream()
    capture.release()
    assert len(backend.captures) == 1 and backend.captures[0].released


def test_usb_failed_open_releases_the_device_lock(backend):
    backend.settings["opened"] = False
    with pytest.raises(RuntimeError, match="Could not open camera"):
        USBCamera(camera_index=0).open_stream()
    lock = camera_module.CameraLock("usb:/dev/video0")
    assert lock.acquire(timeout=0)
    lock.release()


def test_usb_stream_urls_are_not_locked(backend):
    first = USBCamera(camera_index="rtsp://camera.example.invalid/stream").open_stream()
    second = USBCamera(camera_index="rtsp://camera.example.invalid/stream").open_stream()
    assert not isinstance(first, camera_module._SharedCapture) and len(backend.captures) == 2
    first.release(), second.release()


def test_usb_frames_are_shared_with_another_process(backend, tmp_path):
    pytest.importorskip("cv2")  # The child process publishes frames with real OpenCV.
    import subprocess
    import sys

    child = subprocess.Popen([sys.executable, "-c", (
        "import sys, time, numpy as np\n"
        "from AFL.automation.vision.cameras import CameraLock\n"
        "lock = CameraLock('usb:/dev/video7')\n"
        "assert lock.acquire(5)\n"
        "print('locked', flush=True)\n"
        "end = time.monotonic() + 5\n"
        "while time.monotonic() < end and sys.stdin.readable():\n"
        "    lock.publish(np.full((8, 8, 3), 123, np.uint8)); time.sleep(0.05)\n"
        "lock.discard_frame(); lock.release()\n"
    )], stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "locked"
        frame = USBCamera(camera_index=7, lock_timeout_seconds=5).read_frame()
    finally:
        child.kill()
        child.wait()
    assert frame.shape == (8, 8, 3) and abs(int(frame[0, 0, 0]) - 123) <= 2
    assert not backend.captures  # The other process owned the device.


def test_tracking_change_waits_for_a_preset_move_in_progress(backend):
    """A telecast restoring tracking mid-move must not capture or restore the paused setting."""
    backend.tracking.move_polls = 20
    hawkeye_camera = amcrest(preset_poll_seconds=0.01)
    reader = threading.Thread(target=hawkeye_camera.read_frame, args=(2,))
    reader.start()
    deadline = time.monotonic() + 2
    while backend.tracking.writes != [False] and time.monotonic() < deadline:
        time.sleep(0.005)
    assert backend.tracking.writes == [False]  # HawkEye paused tracking and is moving.

    telecast_control = amcrest().motion_tracking_control()  # Blocks until the move is done.
    reader.join()
    assert telecast_control.original_enabled is True  # Not the paused value.
    telecast_control.apply(False)
    telecast_control.restore()
    assert backend.tracking.writes == [False, True, False, True]
    assert backend.tracking.enabled is True


def test_tracking_change_gives_up_after_the_lock_timeout(backend):
    lock = amcrest()._camera_lock()
    assert lock.acquire(timeout=0)
    try:
        with pytest.raises(RuntimeError, match="stayed busy"):
            amcrest(lock_timeout_seconds=0.1).motion_tracking_control()
    finally:
        lock.release()
    control = amcrest(lock_timeout_seconds=0.1).motion_tracking_control()
    assert control.timeout == pytest.approx(5.1)  # HTTP timeout plus the lock wait.


def test_preset_read_returns_to_the_recording_view(backend):
    frame = amcrest(return_preset_location=1).read_frame(preset_location=3)

    assert frame.shape == (24, 32, 3)
    moves = [call["arg2"] for call in backend.tracking.ptz if call["action"] == "start"]
    assert moves == [3, 1]
    assert backend.tracking.enabled_during_move == [False, False]
    assert backend.tracking.writes == [False, True]


def test_return_preset_equal_to_the_read_preset_does_not_move_twice(backend):
    amcrest(return_preset_location=3).read_frame(preset_location=3)
    assert [call["arg2"] for call in backend.tracking.ptz if call["action"] == "start"] == [3]
