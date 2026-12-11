"""CameraHub tests use injected drivers and cameras only."""

import json
import importlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from AFL.automation.APIServer import APIServer
from AFL.automation.APIServer.Driver import Driver
from AFL.automation.APIServer.data.DataTrashcan import DataTrashcan
from AFL.automation.vision.CameraHub import CameraHub, _DEFAULT_CUSTOM_CONFIG
from AFL.automation.vision.USBWebcam import USBWebcam
from AFL.automation.vision.AmcrestNetworkCamera import AmcrestNetworkCamera
from test.test_amcrest_network_camera import backend
from test.test_usb_webcam import FakeCV as RecordingCV


class FakeChild(Driver):
    defaults = {"value": 0}

    def __init__(self, name, value=0):
        self.closed = False
        Driver.__init__(self, name=name, defaults=self.defaults, overrides={"value": value})

    @Driver.queued()
    def identify(self, suffix=""):
        return f"{self.name}:{self.config['value']}{suffix}"

    @Driver.unqueued()
    def child_status(self):
        return {"name": self.name, "closed": self.closed}

    @Driver.queued()
    def close(self):
        self.closed = True
        return {"closed": True}

    def status(self):
        return self.child_status()


class FakeCamera:
    def __init__(self, pixel):
        self.pixel = pixel
        self.released = False

    def isOpened(self):
        return not self.released

    def read(self):
        return True, np.full((2, 3, 3), self.pixel, dtype=np.uint8)

    def get(self, prop):
        return 30.0

    def set(self, *args):
        pass

    def release(self):
        self.released = True


class FakeCV:
    CAP_PROP_FRAME_WIDTH = 1
    CAP_PROP_FRAME_HEIGHT = 2
    CAP_PROP_FPS = 3
    IMWRITE_JPEG_QUALITY = 4

    def imencode(self, *args):
        return True, np.frombuffer(b"JPEG", dtype=np.uint8)


@pytest.fixture(autouse=True)
def isolated_afl_home(monkeypatch, tmp_path):
    monkeypatch.setenv("AFL_HOME", str(tmp_path / "afl"))


def test_named_dispatch_defaulting_and_validation():
    first = FakeChild("first", 1)
    second = FakeChild("second", 2)
    hub = CameraHub([first, second])

    assert hub.execute(task_name="identify", device="second", suffix="!") == "second:2!"
    with pytest.raises(ValueError, match="device is required"):
        hub.execute(task_name="identify")
    with pytest.raises(ValueError, match="Unknown camera"):
        hub.execute(task_name="identify", device="missing")
    with pytest.raises(ValueError, match="Duplicate camera name"):
        CameraHub([first, FakeChild("first")])

    single = CameraHub([FakeChild("only", 3)], name="SingleCameraHub")
    assert single.execute(task_name="identify") == "only:3"


def test_status_close_and_metadata_are_isolated():
    data = DataTrashcan()
    first = FakeChild("first", 1)
    second = FakeChild("second", 2)
    hub = CameraHub([first, second])
    hub.data = data
    hub.dropbox = {}

    hub.pre_execute(task_name="identify", device="second")
    assert data["camera_name"] == "second"
    assert data["camera_driver_class"].endswith(".FakeChild")
    assert hub.config["cameras"]["second"]["config"]["value"] == 2
    assert hub.status()["first"]["closed"] is False

    assert hub.execute(task_name="close", device="first") == {"closed": True}
    assert first.closed and not second.closed
    assert hub.close_all() == {
        "first": {"closed": True},
        "second": {"closed": True},
    }


def test_unqueued_routes_select_independent_webcams(tmp_path):
    cv = FakeCV()
    front = USBWebcam(
        camera=FakeCamera(10),
        opencv=cv,
        name="front",
        overrides={"warmup_seconds": 0, "frame_timeout": 0.5},
    )
    side = USBWebcam(
        camera=FakeCamera(20),
        opencv=cv,
        name="side",
        overrides={"warmup_seconds": 0, "frame_timeout": 0.5},
    )
    hub = CameraHub([front, side])
    assert hub.useful_links["front live stream"] == "/camera_view?device=front"
    assert hub.useful_links["side live stream"] == "/camera_view?device=side"
    server = APIServer("CameraHub", afl_home=tmp_path / "server")
    server.add_standard_routes()
    server.create_queue(hub)
    client = server.app.test_client()

    try:
        queued_commands = client.get("/get_queued_commands")
        assert ["camera_name", ""] in queued_commands.json["start_streaming"]["kwargs"]
        assert queued_commands.json["start_recording"]["kwargs"] == [
            ["camera_name", ""],
            ["filename", None],
        ]

        hub.refresh_quickbar()
        quickbar = hub.quickbar.function_info["start"]["qb"]
        assert quickbar["button_text"] == "Start"
        assert quickbar["params"]["device"]["label"] == "Camera"
        assert quickbar["params"]["device"]["default"] == "front"

        started = hub.execute(task_name="start_streaming", camera_name="front")
        assert started["viewer_url"] == "/camera_view?device=front"
        assert started["feed_url"] == "/camera_feed?device=front"
        assert not side.status()["connected"]
        hub.execute(task_name="start_streaming", device="side")
        assert front.status()["connected"] and side.status()["connected"]

        front_capture = hub.execute(task_name="capture", device="front")
        side_capture = hub.execute(task_name="capture", device="side")
        assert hub.dropbox[front_capture["image_uid"]][0, 0].tolist() == [10, 10, 10]
        assert hub.dropbox[side_capture["image_uid"]][0, 0].tolist() == [20, 20, 20]

        view = client.get("/camera_view", query_string={"device": "front"})
        assert view.status_code == 200
        assert b"/camera_feed?device=front" in view.data

        status = client.get("/get_camera_status", query_string={"device": "front"})
        assert status.status_code == 200
        assert status.json["connected"] is True
        queried = client.get(
            "/query_driver",
            json={"r": "get_camera_status", "device": "side"},
        )
        assert queried.status_code == 200
        assert queried.json["connected"] is True
    finally:
        hub.close_all()


def test_camera_hub_requires_driver_children():
    with pytest.raises(TypeError, match="AFL Driver"):
        CameraHub([object()])
    with pytest.raises(ValueError, match="non-empty"):
        CameraHub([])


def test_default_launch_config_contains_two_usb_webcams():
    cameras = _DEFAULT_CUSTOM_CONFIG["cameras"]

    assert [camera["name"] for camera in cameras] == ["webcam", "webcam2"]
    assert [camera["overrides"]["camera_index"] for camera in cameras] == [0, 2]
    assert cameras[0]["overrides"]["output_dir"] != cameras[1]["overrides"]["output_dir"]


def test_launcher_reconstitutes_multiple_named_cameras(tmp_path):
    config_path = tmp_path / "cameras.json"
    config_path.write_text(json.dumps({
        "_classname": "AFL.automation.vision.CameraHub.CameraHub",
        "cameras": [
            {
                "_classname": "AFL.automation.vision.USBWebcam.USBWebcam",
                "name": "front",
                "overrides": {"camera_index": 0},
            },
            {
                "_classname": "AFL.automation.vision.USBWebcam.USBWebcam",
                "name": "side",
                "overrides": {"camera_index": 1},
            },
        ],
    }))
    script = r'''
import os
from pathlib import Path
import runpy
import sys
from AFL.automation.shared.PersistentConfig import PersistentConfig
from AFL.automation.APIServer import APIServer
original_init = PersistentConfig.__init__
def isolated_init(self, path, *args, **kwargs):
    return original_init(self, Path(os.environ["AFL_HOME"]) / Path(path).name, *args, **kwargs)
PersistentConfig.__init__ = isolated_init
def inspect_server(self, **kwargs):
    assert self.driver.name == "CameraHub"
    assert sorted(self.driver.cameras) == ["front", "side"]
    assert self.driver.cameras["front"].config["camera_index"] == 0
    assert self.driver.cameras["side"].config["camera_index"] == 1
APIServer.run = inspect_server
sys.argv = ["CameraHub", "--config", os.environ["CAMERA_HUB_CONFIG"]]
runpy.run_module("AFL.automation.vision.CameraHub", run_name="__main__", alter_sys=True)
'''
    environment = dict(
        os.environ,
        AFL_HOME=str(tmp_path / "launcher-home"),
        CAMERA_HUB_CONFIG=str(config_path),
        MPLCONFIGDIR=str(tmp_path / "mpl"),
        PYTHONDONTWRITEBYTECODE="1",
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_mixed_cameras_share_start_end_and_redacted_metadata(backend):
    usb = USBWebcam(camera=FakeCamera(10), opencv=RecordingCV(), name="usb",
                    overrides={"warmup_seconds": 0})
    network = AmcrestNetworkCamera(name="network", overrides={
        "host": "camera.example.invalid", "password": "private-camera-password"})
    hub = CameraHub([usb, network])
    hub.data = DataTrashcan()
    hub.dropbox = {}
    try:
        assert "private-camera-password" not in json.dumps(hub.list_cameras())
        assert network.config["password"] == "private-camera-password"
        for name in ("usb", "network"):
            hub.pre_execute(task_name="start", device=name, record=True)
            assert hub.data["camera_name"] == name
            assert hub.execute(task_name="start", device=name, record=True)["recording"]
        assert all(hub.status()[name]["recording"] for name in ("usb", "network"))
        results = hub.end_all()
        for name, result in results.items():
            assert result["saved"] and Path(result["path"]).suffix == ".mp4"
            assert Path(result["path"]).name == f"{name}_latest.mp4"
        assert backend.tracking.enabled
    finally:
        hub.end_all()


def test_device_command_discovery_and_capabilities():
    usb = USBWebcam(camera=FakeCamera(10), opencv=RecordingCV(), name="usb")
    hub = CameraHub([usb, FakeChild("other")])
    server = APIServer("CameraHub")
    server.add_standard_routes()
    server.create_queue(hub)
    client = server.app.test_client()
    commands = client.get("/get_queued_commands").json
    assert commands["start"]["kwargs"] == [["record", False], ["use_motion_tracking", False]]
    assert commands["end"]["kwargs"] == [["save_to_file", None]]
    child_commands = client.get("/get_queued_commands?device=usb").json
    assert child_commands["start_recording"]["kwargs"] == [["filename", None]]
    assert "start" not in client.get("/get_queued_commands?device=other").json
    assert client.get("/get_camera_capabilities?device=usb").json["video_format"] == "mp4"
    with pytest.raises(ValueError, match="not available"):
        hub.execute(task_name="start", device="other")
    with pytest.raises(ValueError, match="device is required"):
        hub.execute(task_name="start")


def test_quickbars_are_independent():
    first = CameraHub([FakeChild("first")], name="first_hub")
    second = CameraHub([FakeChild("second")], name="second_hub")
    first.refresh_quickbar()
    second.refresh_quickbar()
    assert first.quickbar.function_info["start"]["qb"]["params"]["device"]["default"] == "first"
    assert second.quickbar.function_info["start"]["qb"]["params"]["device"]["default"] == "second"


def test_end_all_attempts_children_after_failure():
    class FailingChild(FakeChild):
        def close(self):
            self.closed = True
            raise RuntimeError("cannot close")
    first, second = FailingChild("first"), FakeChild("second")
    hub = CameraHub([first, second])
    with pytest.raises(RuntimeError, match="cannot close"):
        hub.end_all()
    assert first.closed and second.closed


@pytest.mark.parametrize("threaded", [False, True])
def test_hub_validates_actual_server_worker_pool(monkeypatch, threaded):
    cameras = [USBWebcam(camera=FakeCamera(10), opencv=RecordingCV(), name=name,
                         overrides={"max_viewers": 4}) for name in ("first", "second")]
    hub = CameraHub(cameras)
    assert hub.config["server_threads"] == 10
    with pytest.raises(ValueError, match="total max_viewers"):
        hub.validate_server_threads(9)
    module = importlib.import_module("AFL.automation.APIServer.APIServer")
    monkeypatch.setattr(module, "_ADVERTISE_ZEROCONF", False)
    monkeypatch.setattr(module, "_HAVE_WAITRESS", True)
    calls = []
    monkeypatch.setattr(module, "wsgi_serve", lambda app, **kwargs: calls.append(kwargs))
    server = APIServer("CameraHub")
    server.create_queue(hub)
    monkeypatch.setattr(server, "init", lambda: None)
    if threaded:
        thread = server.run_threaded(use_waitress=True, start_thread=False)
        thread.start()
        thread.join(1)
    else:
        server.run(use_waitress=True)
    assert calls[0]["threads"] == 10
    assert all(camera._server_threads == 10 for camera in cameras)
    with pytest.raises(ValueError, match="total max_viewers"):
        server.run_threaded(use_waitress=True, start_thread=False, threads=9)


@pytest.mark.parametrize("first", ["USBWebcam", "CameraHub"])
def test_camera_import_order_does_not_change_signatures(tmp_path, first):
    script = f'''
import importlib
importlib.import_module("AFL.automation.vision.{first}")
from AFL.automation.vision.USBWebcam import USBWebcam
from AFL.automation.vision.CameraHub import CameraHub
camera = USBWebcam()
hub = CameraHub([camera])
assert camera.queued.function_info["start_recording"]["kwargs"] == [("filename", None)]
assert hub.queued.function_info["start_recording"]["kwargs"] == [("camera_name", ""), ("filename", None)]
assert hub.queued.function_info["start"]["kwargs"] == [("record", False), ("use_motion_tracking", False)]
'''
    environment = dict(os.environ, AFL_HOME=str(tmp_path / "isolated"))
    result = subprocess.run([sys.executable, "-c", script], env=environment,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
