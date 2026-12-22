import importlib
from pathlib import Path
import socket
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

pytest.importorskip("cv2")

from AFL.automation.vision.cameras import Camera, USBCamera
from AFL.automation.vision.ExperimentTelecastDriver import ExperimentTelecastDriver

from .test_cameras import FakeCapture, amcrest, backend  # noqa: F401  (backend is a fixture)

telecast_module = importlib.import_module("AFL.automation.vision.ExperimentTelecastDriver")


class FakeStreamCamera(Camera):
    """A camera whose stream is a FakeCapture."""

    read_timeout_seconds = 0.5

    def __init__(self, shape=(24, 32, 3), value=None, disconnect_after=None, opened=True, delay=0.001):
        self.shape, self.value, self.disconnect_after, self.opened = shape, value, disconnect_after, opened
        self.delay = delay
        self.captures = []

    def open_stream(self):
        if not self.opened:
            raise RuntimeError("Could not open the fake camera.")
        capture = FakeCapture(shape=self.shape, value=self.value, disconnect_after=self.disconnect_after,
                              delay=self.delay)
        self.captures.append(capture)
        return capture


def make_driver(cameras, **config):
    overrides = {"stream_port": 0}
    overrides.update(config)
    return ExperimentTelecastDriver(cameras=cameras, overrides=overrides)


@pytest.fixture
def camera(backend):
    return FakeStreamCamera()


@pytest.fixture
def driver(camera):
    instance = make_driver({"cam": camera})
    yield instance
    if instance._session is not None:
        instance.end()


def wait_stopped(driver):
    driver._session.worker.join(timeout=2)
    assert not driver._session.worker.is_alive()


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


# ------------------------------------------------------------ construction
@pytest.mark.parametrize("cameras", [None, {}, {"bad": object()}, {"cls": USBCamera}])
def test_rejects_missing_or_invalid_cameras(cameras):
    with pytest.raises((TypeError, ValueError)):
        ExperimentTelecastDriver(cameras=cameras)


def test_default_config_declares_an_amcrest_camera():
    camera = telecast_module._DEFAULT_CUSTOM_CONFIG["cameras"]["amcrest"]
    assert camera["_classname"] == "AFL.automation.vision.cameras.AmcrestNetworkCamera"
    assert camera["host"] == camera["username"] == camera["password"] == ""


# -------------------------------------------------------------- recording
def test_default_start_does_not_record_or_replace_latest(driver, camera, backend):
    latest = driver.path / "ExperimentTelecast_latest.mp4"
    latest.write_bytes(b"previous recording")

    assert driver.start() == {
        "started": True, "recording": False, "max_recording_seconds": None,
        "cameras": ["cam"], "frame_size": [32, 24], "stream_port": None,
    }
    result = driver.end()

    assert result["saved"] is False
    assert result["path"] is None
    assert not backend.writers
    assert camera.captures[0].released
    assert latest.read_bytes() == b"previous recording"
    assert not list(driver.path.glob("telecast-*"))


def test_default_end_overwrites_latest_with_finalized_recording(driver, camera, backend):
    latest = driver.path / "ExperimentTelecast_latest.mp4"
    for identifier in range(2):
        driver.start(record=True)
        result = driver.end()

        assert result["saved"] is True
        assert result["path"] == str(latest)
        assert result["frame_count"] >= 1
        assert latest.read_bytes() == f"video-{identifier}-finalized".encode()
        assert camera.captures[identifier].released
        assert backend.writers[identifier].released
        assert not list(driver.path.glob("telecast-*"))


@pytest.mark.parametrize("absolute", [False, True])
def test_explicit_mp4_destination(driver, tmp_path, absolute):
    latest = driver.path / "ExperimentTelecast_latest.mp4"
    latest.write_bytes(b"previous recording")
    supplied = tmp_path / "captures" / "experiment.mp4" if absolute else Path("captures/experiment.mp4")
    expected = supplied if absolute else driver.path / supplied

    driver.start(record=True)
    result = driver.end(save_to_file=supplied)

    assert result["path"] == str(expected)
    assert expected.read_bytes().endswith(b"-finalized")
    assert latest.read_bytes() == b"previous recording"


def test_duration_cap_limits_playback_and_releases_cameras(driver, camera, backend):
    driver.config["max_recording_seconds"] = 0.1
    driver.start(record=True)
    wait_stopped(driver)
    assert camera.captures[0].released
    assert backend.writers[0].released

    result = driver.end()
    assert result["capped"] is True
    assert result["frame_count"] == 3
    assert result["duration_seconds"] <= 0.1
    assert backend.writers[0].fps == 30


def test_duration_cap_also_limits_wall_clock_time(driver, backend):
    driver.config["fps"] = 1000
    driver.config["max_recording_seconds"] = 0.08
    began = time.monotonic()
    driver.start(record=True)
    wait_stopped(driver)

    result = driver.end()
    assert result["capped"] is True
    assert result["frame_count"] <= 80
    assert time.monotonic() - began < 1


def test_recording_follows_wall_clock_when_cameras_are_slow(driver, camera, backend):
    camera.delay = 0.1  # the camera delivers 10 fps
    driver.config["fps"] = 50
    driver.start(record=True)
    time.sleep(0.3)
    result = driver.end()

    # ~15 frames for 0.3 s at 50 fps, regardless of how fast the camera delivers.
    assert 8 <= result["frame_count"] <= 25


@pytest.mark.parametrize("fps", [0, -1, float("nan"), float("inf")])
def test_invalid_recording_frame_rate_is_rejected(driver, camera, fps):
    driver.config["fps"] = fps
    with pytest.raises(ValueError, match="fps"):
        driver.start(record=True)
    assert not camera.captures


@pytest.mark.parametrize("seconds", [0, -1, float("nan"), float("inf")])
def test_invalid_recording_cap_is_rejected_before_opening_camera(driver, camera, seconds):
    driver.config["max_recording_seconds"] = seconds
    with pytest.raises(ValueError, match="max_recording_seconds"):
        driver.start(record=True)
    assert not camera.captures


def test_camera_without_frames_fails_and_releases_every_camera(backend):
    good, silent = FakeStreamCamera(), FakeStreamCamera(disconnect_after=0)
    driver = make_driver({"good": good, "silent": silent})

    with pytest.raises(RuntimeError, match="'silent' returned no frames"):
        driver.start(record=True)
    assert good.captures[0].released and silent.captures[0].released
    assert driver._session is None
    assert not list(driver.path.glob("telecast-*"))


def test_camera_open_failure_releases_already_opened_cameras(backend):
    good, broken = FakeStreamCamera(), FakeStreamCamera(opened=False)
    driver = make_driver({"good": good, "broken": broken})

    with pytest.raises(RuntimeError, match="Unable to open camera 'broken'"):
        driver.start()
    assert good.captures[0].released
    assert driver._session is None


def test_amcrest_backend_error_does_not_expose_credentials(backend):
    driver = make_driver({"amcrest": amcrest(username="private-user", password="private-password")})

    def fail(url, *args):
        raise RuntimeError(f"Failed to open {url}")

    backend.module.VideoCapture = fail
    with pytest.raises(RuntimeError) as error:
        driver.start()
    assert "private-user" not in str(error.value)
    assert "private-password" not in str(error.value)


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


def test_stream_loss_saves_partial_clip_and_reports_error(driver, camera):
    camera.disconnect_after = 2
    driver.start(record=True)
    wait_stopped(driver)

    result = driver.end()
    assert result["saved"] is True
    assert result["frame_count"] >= 1
    assert result["error"] == "Camera stream ended or timed out."
    assert camera.captures[0].released


def test_failed_save_preserves_previous_clip_and_allows_retry(driver, monkeypatch):
    latest = driver.path / "ExperimentTelecast_latest.mp4"
    latest.write_bytes(b"previous recording")
    original_copy = telecast_module.shutil.copyfile

    def fail_copy(source, destination):
        Path(destination).write_bytes(b"incomplete copy")
        raise OSError("Destination is full")

    driver.start(record=True)
    monkeypatch.setattr(telecast_module.shutil, "copyfile", fail_copy)
    with pytest.raises(OSError, match="Destination is full"):
        driver.end()

    assert latest.read_bytes() == b"previous recording"
    assert not list(driver.path.glob(".telecast-*.mp4"))
    assert driver._session is not None
    assert not driver._session.worker.is_alive()
    monkeypatch.setattr(telecast_module.shutil, "copyfile", original_copy)
    assert driver.end(save_to_file="retry.mp4")["saved"] is True


def test_end_without_session_is_safe(driver):
    assert driver.end() == {"started": False, "recording": False, "saved": False, "path": None}


def test_mp4_is_decodable_with_real_opencv(driver, backend):
    cv2 = pytest.importorskip("cv2")
    backend.module.VideoWriter = cv2.VideoWriter
    backend.module.VideoWriter_fourcc = cv2.VideoWriter_fourcc
    driver.config["max_recording_seconds"] = 0.1
    driver.start(record=True)
    wait_stopped(driver)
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


# ------------------------------------------------------------- multi-camera
def test_cameras_are_tiled_side_by_side(backend):
    left, right = FakeStreamCamera(value=50), FakeStreamCamera(shape=(48, 32, 3), value=200)
    driver = make_driver({"left": left, "right": right}, label_tiles=False)

    assert driver.start(record=True)["frame_size"] == [64, 24]
    driver.end()

    frame = backend.writers[0].frames[0]
    assert frame.shape == (24, 64, 3)
    assert (frame[:, :32] == 50).all()
    # The taller right camera is letterboxed into its 32x24 tile.
    assert (frame[:, 32 + 10:32 + 22] == 200).all()
    assert (frame[:, 32:32 + 4] == 0).all()


def test_four_cameras_make_a_two_by_two_grid(backend):
    driver = make_driver({str(i): FakeStreamCamera(value=i * 40) for i in range(4)})
    assert driver.start()["frame_size"] == [64, 48]
    driver.end()


def test_tile_size_and_feed_width_cap(backend):
    driver = make_driver({"a": FakeStreamCamera(shape=(1080, 1920, 3)), "b": FakeStreamCamera()})
    assert driver.start()["frame_size"] == [1920, 540]
    driver.end()

    driver.config["tile_size"] = [320, 240]
    assert driver.start()["frame_size"] == [640, 240]
    driver.end()


def test_one_lost_camera_shows_no_signal_and_the_telecast_continues(backend):
    steady, flaky = FakeStreamCamera(), FakeStreamCamera(disconnect_after=2)
    driver = make_driver({"steady": steady, "flaky": flaky})
    driver.start(record=True)
    deadline = time.monotonic() + 2
    while not driver.status()["camera_errors"] and time.monotonic() < deadline:
        time.sleep(0.01)

    status = driver.status()
    assert status["running"] is True
    assert status["camera_errors"] == {"flaky": "Camera stream ended or timed out."}
    result = driver.end()
    assert result["error"] is None
    assert result["camera_errors"] == {"flaky": "Camera stream ended or timed out."}
    assert steady.captures[0].released and flaky.captures[0].released


def test_telecast_stops_when_every_camera_is_lost(backend):
    driver = make_driver({"a": FakeStreamCamera(disconnect_after=2), "b": FakeStreamCamera(disconnect_after=2)})
    driver.start()
    wait_stopped(driver)

    assert driver.end()["error"] == "a: Camera stream ended or timed out.; b: Camera stream ended or timed out."


# ------------------------------------------- camera-owned view settings
def test_telecast_has_no_tracking_option(backend):
    driver = make_driver({"amcrest": amcrest()})
    with pytest.raises(TypeError):
        driver.start(use_motion_tracking=True)
    assert "use_motion_tracking" not in driver.config


@pytest.mark.parametrize("enabled", [False, True])
def test_telecast_leaves_the_camera_tracking_setting_in_place(backend, enabled):
    driver = make_driver({"amcrest": amcrest(motion_tracking=enabled)})
    backend.tracking.enabled = not enabled
    driver.start(record=True)
    assert backend.tracking.enabled is enabled
    driver.end()
    assert backend.tracking.enabled is enabled
    assert backend.tracking.writes == [enabled]


def test_telecast_shows_a_preset_camera_at_its_preset(backend):
    driver = make_driver({"usb": FakeStreamCamera(), "fixed": amcrest(preset_location=3)})
    backend.tracking.enabled = True
    driver.start()
    assert backend.tracking.enabled is False
    assert [call["arg2"] for call in backend.tracking.ptz if call.get("code") == "GotoPreset"] == [3]
    driver.end()
    assert backend.tracking.enabled is False


def test_failed_preset_move_aborts_start(backend):
    driver = make_driver({"fixed": amcrest(preset_location=3)})
    backend.tracking.reject_preset = True
    with pytest.raises(RuntimeError, match="'fixed'.*preset 3"):
        driver.start()
    assert driver._session is None


# ---------------------------------------------------------------- viewing
def test_frame_and_status(driver):
    with pytest.raises(RuntimeError, match="No telecast"):
        driver.frame()
    assert driver.status()["running"] is False

    driver.start()
    jpeg = driver.frame().getvalue()
    assert jpeg[:2] == b"\xff\xd8"
    status = driver.status()
    assert status["running"] is True and status["recording"] is False
    assert status["frame_size"] == [32, 24]


def test_telecast_frame_status_and_commands_through_api(driver):
    from AFL.automation.APIServer import APIServer

    server = APIServer(name="TelecastAPI")
    server.add_standard_routes()
    server.create_queue(driver)
    client = server.app.test_client()
    driver.start()
    try:
        frame = client.get("/frame")
        assert frame.status_code == 200
        assert frame.mimetype == "image/jpeg"
        assert frame.data.startswith(b"\xff\xd8")
        status = client.get("/query_driver?r=status")
        assert status.status_code == 200
        assert status.get_json()["running"] is True
        assert status.get_json()["cameras"] == ["cam"]
        assert {"start", "end"} <= client.get("/get_queued_commands").get_json().keys()
        assert {"frame", "status"} <= client.get("/get_unqueued_commands").get_json().keys()
    finally:
        driver.end()


def test_mjpeg_stream_server(camera):
    port = free_port()
    driver = make_driver({"cam": camera}, stream_port=port, stream_bind_address="127.0.0.1", stream_fps=50)
    base = f"http://127.0.0.1:{port}"
    try:
        assert driver.start()["stream_port"] == port

        with urllib.request.urlopen(f"{base}/frame", timeout=2) as response:
            assert response.headers["Content-Type"] == "image/jpeg"
            assert response.read()[:2] == b"\xff\xd8"
        with urllib.request.urlopen(f"{base}/stream", timeout=2) as response:
            assert response.headers["Content-Type"].startswith("multipart/x-mixed-replace")
            assert response.read(64).startswith(b"--frame\r\nContent-Type: image/jpeg")
    finally:
        driver.end()

    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(f"{base}/frame", timeout=2)
    assert error.value.code == 503
    driver._stream_server.shutdown()
    driver._stream_server.server_close()


def test_recording_start_logs_stream_link(camera, monkeypatch):
    port = free_port()
    driver = make_driver({"cam": camera}, stream_port=port, stream_bind_address="127.0.0.1")
    messages = []
    monkeypatch.setattr(driver, "log_info", messages.append)
    try:
        driver.start()
        driver.end()
        assert messages == []  # Live-only telecasts do not announce a recording.
        driver.start(record=True)
        driver.end()
        assert messages == [f"Telecast recording started; live stream at http://127.0.0.1:{port}/stream"]
    finally:
        driver._stream_server.shutdown()
        driver._stream_server.server_close()


def test_wildcard_stream_link_uses_hostname(camera, monkeypatch):
    monkeypatch.setattr(telecast_module.socket, "gethostname", lambda: "lab-pc")
    driver = make_driver({"cam": camera}, stream_bind_address="0.0.0.0")
    assert driver.stream_url(5076) == "http://lab-pc:5076/stream"


def test_stream_port_in_use_does_not_block_the_telecast(camera):
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        driver = make_driver({"cam": camera}, stream_port=port, stream_bind_address="127.0.0.1")
        assert driver.start()["stream_port"] is None
        driver.end()


# ------------------------------------------------- sharing with HawkEye
def test_hawkeye_reads_the_usb_camera_while_the_telecast_records_it(backend):
    driver = make_driver({"usb": USBCamera(camera_index=0)})
    driver.start(record=True)
    try:
        # HawkEye builds its own USBCamera for the same device in its own server.
        frame = USBCamera(camera_index=0, warmup_delay=0.01, lock_timeout_seconds=5).read_frame()
        assert frame.shape == (24, 32, 3)
        assert len(backend.captures) == 1  # The recording kept the only device capture.
        assert driver.status()["recording"] and not driver.status()["camera_errors"]
    finally:
        result = driver.end()
    assert result["saved"] and not result["camera_errors"]
    assert backend.captures[0].released
