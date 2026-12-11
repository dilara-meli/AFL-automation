"""OpenCV USB webcam with shared live viewing, still capture, and recording."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
import threading
import time
import uuid
from urllib.parse import urlencode

from flask import Response, abort, send_file, url_for
import lazy_loader as lazy

from AFL.automation.APIServer.Driver import Driver
from AFL.automation.vision.ImageProcessing import ImageProcessing
from AFL.automation.vision.CameraHelper import (
    CameraSession, FrameSizeChanged, VideoRecording, camera_capabilities, camera_status,
    end_destination, end_result, positive_number, recording_settings, start_result,
    stop_worker, validate_start, worker_running,
)


class USBWebcam(ImageProcessing, Driver):
    """Share one camera between browser viewers and queued recording commands.

    An injected ``camera`` implements OpenCV's read/isOpened interface and is
    not released by this driver. ``opencv`` may be injected for offline tests.
    Construction does not open hardware. Camera settings take effect on open;
    worker settings take effect when the server starts.
    """

    defaults = {
        "camera_index": 0,
        "resolution": [1280, 720],
        "fps": 30,
        "warmup_seconds": 0.2,
        "jpeg_quality": 80,
        "output_dir": "camera_videos",
        "image_format": "jpg",
        "frame_timeout": 5.0,
        "server_threads": 8,
        "max_viewers": 3,
        "max_recording_seconds": None,
    }

    def __init__(self, camera=None, overrides=None, name="USBWebcam",
                 initialize_driver=True, opencv=None):
        if initialize_driver:
            Driver.__init__(self, name=name, defaults=self.gather_defaults(),
                            overrides=overrides, useful_links={"USB webcam": "/camera_view"})
        self.camera = camera
        self._owns_camera = camera is None
        self._opencv = opencv
        self._condition = threading.Condition()
        self._capture_stop = threading.Event()
        self._capture_thread = None
        self._record_stop = threading.Event()
        self._record_thread = None
        self._recording = None
        self._last_recording = None
        self._last_saved_path = None
        self._background_image = None
        self._last_image = None
        self._frame = None
        self._jpeg = None
        self._sequence = 0
        self._frame_time = None
        self._error = None
        self._viewers = 0
        self._streaming = False
        self._actual = None
        self._server_threads = None
        self._container_device_name = None
        self._session_lock = threading.RLock()
        self._session = None
        self._pending_recording = None

    def _route_path(self, route, **query):
        """Build a standalone or container-aware driver route."""
        if self._container_device_name is not None:
            query["device"] = self._container_device_name
        return route if not query else route + "?" + urlencode(query)

    def _cv(self):
        if self._opencv is None:
            self._opencv = lazy.load("cv2", require="AFL-automation[vision]")
        return self._opencv

    def _settings(self):
        resolution = self.config["resolution"]
        if not isinstance(resolution, (list, tuple)) or len(resolution) != 2:
            raise ValueError("resolution must be [width, height]")
        if any(isinstance(v, bool) or int(v) != v or v <= 0 for v in resolution):
            raise ValueError("resolution must contain positive integers")
        fps = positive_number(self.config["fps"], "fps")
        timeout = positive_number(self.config["frame_timeout"], "frame_timeout")
        warmup = float(self.config["warmup_seconds"])
        quality = self.config["jpeg_quality"]
        if not math.isfinite(warmup) or warmup < 0:
            raise ValueError("warmup_seconds must be finite and nonnegative")
        if isinstance(quality, bool) or int(quality) != quality or not 1 <= quality <= 100:
            raise ValueError("jpeg_quality must be an integer from 1 to 100")
        threads, viewers = self.config["server_threads"], self.config["max_viewers"]
        if any(isinstance(v, bool) or int(v) != v for v in (threads, viewers)):
            raise ValueError("server_threads and max_viewers must be integers")
        effective_threads = self._server_threads if self._server_threads is not None else threads
        if viewers < 1 or effective_threads < viewers + 2:
            raise ValueError("server_threads must leave two workers beyond max_viewers")
        return tuple(map(int, resolution)), fps, timeout, warmup, int(quality)

    @Driver.queued()
    def open(self):
        """Open the camera and wait for its first usable frame."""
        resolution, fps, timeout, warmup, quality = self._settings()
        if self._capture_thread is not None and self._capture_thread.is_alive():
            if self._capture_stop.is_set() or self._error:
                raise RuntimeError("Previous camera worker has not stopped; close before reopening")
            return self.get_camera_status()
        cv = self._cv()
        if self.camera is None:
            self.camera = cv.VideoCapture(self.config["camera_index"])
        if not self.camera.isOpened():
            if self._owns_camera:
                self.camera.release()
                self.camera = None
            raise RuntimeError(f"Cannot open camera {self.config['camera_index']!r}")
        try:
            if self._owns_camera:
                self.camera.set(cv.CAP_PROP_FRAME_WIDTH, resolution[0])
                self.camera.set(cv.CAP_PROP_FRAME_HEIGHT, resolution[1])
                self.camera.set(cv.CAP_PROP_FPS, fps)
            with self._condition:
                self._frame = self._jpeg = None
                self._error = None
                self._actual = None
                self._capture_stop.clear()
            self._capture_thread = threading.Thread(
                target=self._capture_loop, args=(fps, warmup, quality),
                name=f"{self.name}-capture", daemon=True)
            self._capture_thread.start()
            self._fresh_frame(timeout)
        except Exception:
            self._stop_capture()
            if self._owns_camera and self.camera is not None:
                self.camera.release()
                self.camera = None
            raise
        return self.get_camera_status()

    def _capture_loop(self, fps, warmup, quality):
        try:
            if self._capture_stop.wait(warmup):
                return
            while not self._capture_stop.is_set():
                started = time.monotonic()
                ok, frame = self.camera.read()
                if not ok or frame is None:
                    raise RuntimeError("Camera frame read failed; check USB connection")
                cv = self._cv()
                ok, jpeg = cv.imencode(".jpg", frame, [cv.IMWRITE_JPEG_QUALITY, quality])
                if not ok:
                    raise RuntimeError("Camera JPEG encoding failed")
                with self._condition:
                    self._frame = frame.copy()  # OpenCV BGR; convert only for dropbox images.
                    self._jpeg = jpeg.tobytes()
                    self._sequence += 1
                    self._frame_time = time.monotonic()
                    actual_fps = float(self.camera.get(cv.CAP_PROP_FPS))
                    self._actual = {"resolution": [frame.shape[1], frame.shape[0]],
                                    "fps": actual_fps if math.isfinite(actual_fps) and actual_fps > 0 else None}
                    self._condition.notify_all()
                self._capture_stop.wait(max(0, 1 / fps - (time.monotonic() - started)))
        except Exception as exc:
            with self._condition:
                self._error = str(exc)
            self.log_error(f"Webcam capture failed: {exc}")
            self._record_stop.set()
        finally:
            if self._owns_camera and self.camera is not None:
                self.camera.release()
                self.camera = None
            with self._condition:
                self._capture_stop.set()
                self._condition.notify_all()

    def _fresh_frame(self, timeout=None):
        timeout = float(self.config["frame_timeout"]) if timeout is None else timeout
        deadline = time.monotonic() + timeout
        with self._condition:
            while self._frame is None and not self._error and not self._capture_stop.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("Timed out waiting for a camera frame")
                self._condition.wait(remaining)
            if self._error:
                raise RuntimeError(self._error)
            if self._frame is None or self._capture_stop.is_set():
                raise RuntimeError("Camera is closed")
            if time.monotonic() - self._frame_time > timeout:
                raise RuntimeError("Camera frame is stale")
            return self._frame.copy()

    def _output_dir(self):
        directory = Path(self.config["output_dir"]).expanduser()
        if not directory.is_absolute():
            directory = self.path / directory
        return directory.resolve()

    def _output_path(self, filename, suffix):
        directory = self._output_dir()
        if filename is None:
            filename = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + suffix
        if not isinstance(filename, str) or not filename or Path(filename).name != filename or filename.startswith(".") or "\\" in filename:
            raise ValueError("filename must be a non-hidden basename")
        if not Path(filename).suffix:
            filename += suffix
        if Path(filename).suffix.lower() != suffix:
            raise ValueError(f"filename must end in {suffix}")
        path = directory / filename
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Output already exists: {filename}")
        directory.mkdir(parents=True, exist_ok=True)
        return path

    @Driver.queued()
    def capture(self, save=False, filename=None):
        """Capture RGB pixels into the dropbox, or save an image on the server."""
        suffix = "." + str(self.config["image_format"]).lstrip(".").lower()
        if suffix not in (".jpg", ".jpeg", ".png"):
            raise ValueError("image_format must be jpg, jpeg, or png")
        path = self._output_path(filename, suffix) if save else None
        self.open()
        frame = self._fresh_frame()
        if save:
            if not self._cv().imwrite(str(path), frame):
                raise RuntimeError("Image write failed")
            self._last_saved_path = str(path)
            return {"saved": True, "path": str(path)}
        image = frame[..., ::-1].copy()
        self._last_image = image
        if self.dropbox is None:
            self.dropbox = {}
        uid = "DB-" + str(uuid.uuid4())
        self.dropbox[uid] = image
        return {"saved": False, "image_uid": uid, "shape": list(image.shape), "dtype": str(image.dtype)}

    @Driver.queued()
    def start_streaming(self):
        """Enable browser viewing; opening a read-only route never starts capture."""
        self.open()
        with self._condition:
            self._streaming = True
        return {
            "streaming": True,
            "viewer_url": self._route_path("/camera_view"),
            "feed_url": self._route_path("/camera_feed"),
        }

    @Driver.queued()
    def stop_streaming(self):
        """Disconnect viewers and release the camera unless a recording is active."""
        if self._record_thread is not None and self._record_thread.is_alive():
            raise RuntimeError("Stop recording before stopping streaming")
        self._stop_capture()
        return {"streaming": False}

    def _notify_waiters(self):
        with self._condition:
            self._condition.notify_all()

    def _stop_capture(self):
        with self._condition:
            self._streaming = False
        stop_worker(self._capture_thread, self._capture_stop, float(self.config["frame_timeout"]) + 1,
                    "Camera worker did not stop; device read may be blocked", notify=self._notify_waiters)
        self._capture_thread = None
        with self._condition:
            self._frame = self._jpeg = None

    @Driver.unqueued()
    def get_camera_capabilities(self):
        return camera_capabilities(browser_viewing=True, motion_tracking=False)

    @Driver.queued()
    def start(self, record=False, use_motion_tracking=False):
        """Open shared live capture and optionally record MP4 until end()."""
        validate_start(record, use_motion_tracking, supports_motion_tracking=False)
        _, maximum = (recording_settings(self.config["fps"], self.config["max_recording_seconds"])
                      if record else (None, None))
        with self._session_lock:
            if self._session is not None or self._pending_recording is not None:
                raise RuntimeError("Call end() before starting another camera session")
            self._session = CameraSession(stop_event=self._capture_stop)
            try:
                self.open()
                self._session.worker = self._capture_thread
                if record:
                    self._begin_recording(None, maximum)
                with self._condition:
                    self._streaming = True
            except Exception:
                self._session = self._session if self._pending_recording is not None else None
                self._stop_capture()
                raise
        return start_result(record, maximum, use_motion_tracking)

    @Driver.queued()
    def end(self, save_to_file=None):
        """Close capture and save the finalized MP4; failed saves can be retried."""
        with self._session_lock:
            state = self._session.recording if self._session is not None else self._pending_recording
            if self._session is None and state is None:
                self._stop_capture()
                return end_result(empty=True)
            destination = end_destination(self.path, self.name, save_to_file, has_recording=state is not None)
            try:
                self._join_recording()
            finally:
                self._stop_capture()
            if state is not None:
                if state.fatal_error:
                    raise RuntimeError(state.fatal_error)
                state.save(destination)
            result = end_result(state, destination)
            with self._condition:
                if state:
                    self._last_recording = dict(result)
                    self._last_saved_path = result["path"]
                self._pending_recording = None
                self._session = None
            return result

    @Driver.queued()
    def start_recording(self, filename=None):
        """Compatibility command: record MP4 to a basename under output_dir."""
        with self._session_lock:
            if self._session is not None:
                raise RuntimeError("Call end() before using legacy recording commands")
            if self._pending_recording is not None:
                raise RuntimeError("A recording is already active or awaiting finalization")
            path = self._output_path(filename, ".mp4")
            self.open()
            return self._begin_recording(path)

    def _begin_recording(self, path, maximum=None):
        cv = self._cv()
        with self._condition:
            frame = self._fresh_frame()
            sequence = self._sequence
        fps = float(self.config["fps"])
        directory = path.parent if path is not None else self.path
        try:
            state = VideoRecording.open(cv, directory, self.name, frame, fps, maximum, path=path)
        except Exception as exc:
            raise RuntimeError(str(exc)) from exc
        with self._condition:
            self._record_stop.clear()
            self._recording = state.snapshot(recording=True)
            self._recording["duration"] = 0.0
            if path:
                self._recording["download_url"] = self._route_path("/download_recording", filename=path.name)
            self._last_recording = None
            self._pending_recording = state
            if self._session is not None:
                self._session.recording = state
            self._record_thread = threading.Thread(
                target=self._record_loop, args=(state, sequence),
                name=f"{self.name}-record", daemon=True)
            self._record_thread.start()
            return dict(self._recording)

    def _record_loop(self, state, sequence):
        try:
            while not self._record_stop.is_set():
                if state.reached_limit():
                    break
                with self._condition:
                    ready = self._condition.wait_for(
                        lambda: self._sequence != sequence or self._record_stop.is_set()
                        or self._capture_stop.is_set() or self._error,
                        timeout=state.wait_timeout(float(self.config["frame_timeout"])))
                    if self._error:
                        state.error = self._error
                        break
                    if self._record_stop.is_set():
                        break
                    if state.reached_limit():
                        break
                    if not ready or self._capture_stop.is_set():
                        state.error = "Camera frame timed out or capture stopped"
                        break
                    frame, sequence = self._frame.copy(), self._sequence
                state.write(frame)
                with self._condition:
                    self._recording.update(frame_count=state.frame_count,
                                           duration=state.elapsed_seconds,
                                           duration_seconds=state.duration_seconds)
                self._record_stop.wait(max(0, state.started + (state.frame_count - 1) / state.fps - time.monotonic()))
            if self._error:
                state.error = self._error
        except FrameSizeChanged as exc:
            state.error = str(exc)
        except Exception as exc:
            state.fatal_error = state.error = str(exc)
            self.log_error(f"Webcam recording failed: {exc}")
        finally:
            try:
                state.finalize()
            except Exception as exc:
                state.fatal_error = state.error = str(exc)
            if state.capped:
                try:
                    self._stop_capture()
                except Exception as exc:
                    state.error = str(exc)
            publication_error = None
            if state.path is not None and not state.fatal_error:
                try:
                    state.publish()
                except Exception as exc:
                    publication_error = str(exc)
            with self._condition:
                self._recording.update(recording=False, completed=not state.error and state.saved,
                                       saved=state.saved, error=state.error or publication_error,
                                       frame_count=state.frame_count, duration=state.elapsed_seconds,
                                       duration_seconds=state.duration_seconds, capped=state.capped)
                state.result = dict(self._recording)
                self._last_recording = dict(state.result)
                self._recording = None
                if state.saved:
                    self._last_saved_path = str(state.path)
                self._condition.notify_all()
            self._record_stop.set()

    def _join_recording(self):
        stop_worker(self._record_thread, self._record_stop, float(self.config["frame_timeout"]) + 1,
                    "Video writer did not stop; finalization is still pending", notify=self._notify_waiters)
        self._record_thread = None

    @Driver.queued()
    def stop_recording(self):
        """Finalize a legacy recording; canonical sessions use end()."""
        with self._session_lock:
            if self._session is not None:
                raise RuntimeError("Use end() to finish this camera session")
            self._join_recording()
            state = self._pending_recording
            if state is not None:
                if state.fatal_error:
                    raise RuntimeError(f"Recording failed: {state.fatal_error}")
                if not state.saved:
                    state.publish()
                    state.result.update(saved=True, completed=state.error is None, error=state.error)
                    self._last_recording = dict(state.result)
                    self._last_saved_path = str(state.path)
                self._pending_recording = None
            with self._condition:
                result = dict(self._last_recording) if self._last_recording else {"recording": False}
            if result.get("error"):
                raise RuntimeError(f"Recording failed: {result['error']}")
            return result

    @Driver.queued()
    def record_video(self, duration, filename=None):
        """Record for finite positive seconds, blocking this queued task until finalized."""
        duration = positive_number(duration, "duration")
        self.start_recording(filename)
        self._record_stop.wait(duration)
        return self.stop_recording()

    @Driver.queued()
    def close(self):
        """Finalize recording and stop capture, including when recording has failed."""
        if self._session is not None:
            self.end()
        else:
            try:
                self.stop_recording()
            finally:
                self._stop_capture()
        return {"closed": True}

    @Driver.unqueued()
    def get_camera_status(self):
        """Return cached camera, viewer, and recording state without hardware I/O."""
        with self._condition:
            return camera_status(
                connected=self._session.connected if self._session is not None
                          else worker_running(self._capture_thread, self._capture_stop),
                recording=self._recording, last_recording=self._last_recording, error=self._error,
                pending_finalization=self._pending_recording and not self._recording
                                     and not self._pending_recording.saved,
                streaming=self._streaming and not self._capture_stop.is_set(),
                viewers=self._viewers, capture_settings=self._actual, last_saved_path=self._last_saved_path)

    def status(self):
        return self.get_camera_status()

    def validate_server_threads(self, threads):
        """Validate the actual WSGI pool, including explicit run(threads=...) overrides."""
        viewers = self.config["max_viewers"]
        if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
            raise ValueError("server threads must be a positive integer")
        if isinstance(viewers, bool) or not isinstance(viewers, int) or viewers < 1 or threads < viewers + 2:
            raise ValueError("server_threads must leave two workers beyond max_viewers")
        self._server_threads = threads

    @Driver.unqueued()
    def list_recordings(self):
        """List finalized recordings, including files saved during earlier sessions."""
        directory = self._output_dir()
        paths = set(directory.glob("*.mp4")) | set(directory.glob("*.avi"))
        latest = self.path / f"{self.name}_latest.mp4"
        if latest.exists():
            paths.add(latest)
        return [{"filename": p.name, "size_bytes": p.stat().st_size}
                for p in sorted(paths)
                if not p.name.startswith(".") and not p.is_symlink() and p.is_file()]

    @Driver.unqueued(render_hint="response")
    def camera_view(self, **kwargs):
        """A read-only browser viewer; start streaming through the normal client first."""
        route_kwargs = {}
        if self._container_device_name is not None:
            route_kwargs["device"] = self._container_device_name
        feed = url_for("camera_feed", **route_kwargs)
        return Response(f'<!doctype html><html><head><title>USBWebcam</title></head>'
                        f'<body><h1>USBWebcam</h1><img src="{feed}" alt="Live webcam feed" '
                        'style="max-width:100%;height:auto"><p>Call start() with your AFL client '
                        'before opening this page.</p></body></html>', mimetype="text/html")

    @Driver.unqueued(render_hint="response")
    def camera_feed(self, **kwargs):
        """Stream shared JPEG frames without acquiring a separate camera handle."""
        with self._condition:
            if self._server_threads is not None and int(self.config["max_viewers"]) > self._server_threads - 2:
                abort(503, description="Viewer limit exceeds the running server worker capacity")
            if not self._streaming or self._capture_stop.is_set() or self._error:
                abort(503, description=self._error or "Streaming is not running")
            if self._viewers >= int(self.config["max_viewers"]):
                abort(503, description="Maximum viewers reached")
            self._viewers += 1
            epoch = self._capture_thread
        def frames():
            sequence = -1
            try:
                while True:
                    with self._condition:
                        ready = self._condition.wait_for(
                            lambda: self._sequence != sequence or not self._streaming
                            or self._capture_stop.is_set() or epoch is not self._capture_thread,
                            timeout=float(self.config["frame_timeout"]))
                        if not ready or not self._streaming or self._capture_stop.is_set() or epoch is not self._capture_thread:
                            return
                        jpeg, sequence = self._jpeg, self._sequence
                    yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"
            finally:
                release()
        released = False
        def release():
            nonlocal released
            with self._condition:
                if not released:
                    self._viewers -= 1
                    released = True
        response = Response(frames(), content_type="multipart/x-mixed-replace; boundary=frame",
                            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
        response.call_on_close(release)
        return response

    @Driver.unqueued(render_hint="response")
    def download_recording(self, filename=None, **kwargs):
        """Download a finalized MP4, an older AVI, or the canonical latest clip."""
        if not isinstance(filename, str) or not filename or Path(filename).name != filename or filename.startswith(".") or "\\" in filename or Path(filename).suffix.lower() not in (".mp4", ".avi"):
            abort(400, description="filename must be an MP4 or AVI basename")
        latest = self.path / f"{self.name}_latest.mp4"
        path = latest if filename == latest.name and (latest.exists() or latest.is_symlink()) else self._output_dir() / filename
        with self._condition:
            if self._recording and self._recording["path"] == str(path):
                abort(409, description="Recording has not been finalized")
        if path.is_symlink() or not path.is_file():
            abort(404, description="Recording not found")
        return send_file(path, mimetype="video/mp4" if path.suffix.lower() == ".mp4" else "video/x-msvideo", as_attachment=True, download_name=filename)


_DEFAULT_CUSTOM_CONFIG = {"_classname": "AFL.automation.vision.USBWebcam.USBWebcam", "overrides": {}}
_DEFAULT_PORT = 5097

if __name__ == "__main__":
    from AFL.automation.shared.launcher import *
