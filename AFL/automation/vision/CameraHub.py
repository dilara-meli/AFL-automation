"""A single AFL driver that hosts one or more named camera drivers."""

from __future__ import annotations

from collections.abc import Sequence
from urllib.parse import urlencode

from AFL.automation.APIServer.Driver import Driver


class CameraHub(Driver):
    """Expose independent, potentially heterogeneous cameras through one server.

    Child cameras remain normal AFL drivers.  Queued and unqueued calls select a
    child with the standard ``device`` argument.  For a one-camera hub the
    argument may be omitted; a multi-camera hub requires it.
    """

    defaults = {"cameras": {}}

    def __init__(self, cameras: Sequence[Driver], overrides=None, name="CameraHub"):
        if not isinstance(cameras, (list, tuple)) or not cameras:
            raise ValueError("cameras must be a non-empty list or tuple of drivers")

        self.cameras = {}
        for camera in cameras:
            if not isinstance(camera, Driver):
                raise TypeError("every camera must be an AFL Driver instance")
            camera_name = getattr(camera, "name", None)
            if not isinstance(camera_name, str) or not camera_name.strip():
                raise ValueError("every camera must have a non-empty name")
            if camera_name in self.cameras:
                raise ValueError(f"Duplicate camera name: {camera_name!r}")
            self.cameras[camera_name] = camera
            camera._container_device_name = camera_name

        Driver.__init__(
            self,
            name=name,
            defaults={"cameras": self._camera_config_snapshot()},
            overrides=overrides,
            useful_links=self._camera_useful_links(),
        )

    def _camera_useful_links(self):
        """Build server-page links for children that provide a live viewer."""
        links = {}
        for camera_name, camera in self.cameras.items():
            if not callable(getattr(camera, "camera_view", None)):
                continue
            route = "/camera_view"
            if len(self.cameras) > 1:
                route += "?" + urlencode({"device": camera_name})
            links[f"{camera_name} live stream"] = route
        return links

    @staticmethod
    def _class_name(camera):
        cls = type(camera)
        return f"{cls.__module__}.{cls.__qualname__}"

    def _camera_config_snapshot(self):
        return {
            camera_name: {
                "driver_class": self._class_name(camera),
                "config": dict(camera.config.config),
            }
            for camera_name, camera in self.cameras.items()
        }

    def _sync_camera_config(self):
        snapshot = self._camera_config_snapshot()
        if self.config.get("cameras") != snapshot:
            self.config["cameras"] = snapshot

    def _bind_camera(self, camera):
        """Share server-owned resources with a child before dispatch."""
        camera.app = self.app
        camera.data = self.data
        camera.dropbox = self.dropbox
        if hasattr(self, "_queue"):
            camera._queue = self._queue
        return camera

    def resolve_device(self, device=None):
        """Resolve a camera name, defaulting only for a one-camera hub."""
        if device is None or device == "":
            if len(self.cameras) != 1:
                names = ", ".join(sorted(self.cameras))
                raise ValueError(f"device is required; configured cameras: {names}")
            camera = next(iter(self.cameras.values()))
        else:
            try:
                camera = self.cameras[device]
            except KeyError as exc:
                names = ", ".join(sorted(self.cameras))
                raise ValueError(
                    f"Unknown camera {device!r}; configured cameras: {names}"
                ) from exc
        return self._bind_camera(camera)

    def _camera_for_task(self, task_name, device=None):
        if device is None and callable(getattr(self, task_name, None)):
            return None
        return self.resolve_device(device)

    def execute(self, **kwargs):
        task_name = kwargs.pop("task_name", None)
        if task_name is None:
            raise ValueError("No task_name field; cannot select a camera operation")
        device = kwargs.pop("device", None)
        camera = self._camera_for_task(task_name, device)
        target = self if camera is None else camera
        try:
            operation = getattr(target, task_name)
        except AttributeError as exc:
            target_name = self.name if camera is None else camera.name
            raise ValueError(
                f"Operation {task_name!r} is not available on {target_name!r}"
            ) from exc
        return operation(**kwargs)

    def pre_execute(self, **kwargs):
        task_name = kwargs.get("task_name")
        device = kwargs.get("device")
        if device is None and task_name in {"start_streaming", "start_recording"}:
            device = kwargs.get("camera_name")
        if task_name in {"start_streaming", "start_recording"} and device is not None:
            camera = self.resolve_device(device)
        else:
            camera = self._camera_for_task(task_name, device)
        self._sync_camera_config()
        if camera is not None and self.data is not None:
            self.data["camera_name"] = camera.name
            self.data["camera_driver_class"] = self._class_name(camera)

    @Driver.quickbar(
        qb={
            "button_text": "Start Streaming",
            "params": {
                "camera_name": {
                    "label": "Camera Name",
                    "type": "text",
                    "default": "",
                }
            },
        }
    )
    @Driver.queued()
    def start_streaming(self, camera_name=""):
        """Start the live stream for a named camera."""
        return self.resolve_device(camera_name).start_streaming()

    @Driver.queued()
    def start_recording(self, camera_name="", filename=None):
        """Start recording on a named camera."""
        return self.resolve_device(camera_name).start_recording(filename)

    def refresh_quickbar(self):
        """Default the streaming control to the first configured camera."""
        command = self.quickbar.function_info.get("start_streaming")
        if command is not None:
            command["qb"]["params"]["camera_name"]["default"] = next(iter(self.cameras))

    @Driver.queued()
    def close_all(self):
        """Close every configured camera, attempting all cameras on failure."""
        results = {}
        errors = {}
        for camera_name, camera in self.cameras.items():
            camera = self._bind_camera(camera)
            close = getattr(camera, "close", None)
            if close is None:
                results[camera_name] = {"closed": False, "unsupported": True}
                continue
            try:
                results[camera_name] = close()
            except Exception as exc:
                errors[camera_name] = str(exc)
        if errors:
            raise RuntimeError(f"Failed to close cameras: {errors}")
        return results

    @Driver.unqueued()
    def list_cameras(self):
        """Return configured camera names, implementations, and settings."""
        self._sync_camera_config()
        return self.config["cameras"]

    def status(self):
        status = {}
        for camera_name, camera in self.cameras.items():
            try:
                status[camera_name] = self._bind_camera(camera).status()
            except Exception as exc:
                status[camera_name] = {"error": str(exc)}
        return status


_DEFAULT_CUSTOM_CONFIG = {
    "_classname": "AFL.automation.vision.CameraHub.CameraHub",
    "cameras": [
        {
            "_classname": "AFL.automation.vision.USBWebcam.USBWebcam",
            "name": "webcam",
            "overrides": {
                "camera_index": 0,
                "output_dir": "camera_videos",
            },
        },
        {
            "_classname": "AFL.automation.vision.USBWebcam.USBWebcam",
            "name": "webcam2",
            "overrides": {
                "camera_index": 2,
                "output_dir": "camera_videos_2",
            },
        },
    ],
}
_DEFAULT_PORT = 5098

if __name__ == "__main__":
    from AFL.automation.shared.launcher import *
