"""ExperimentTelecastDriver: a live, recordable feed from one or more cameras.

The driver combines any cameras from :mod:`AFL.automation.vision.cameras`
(``USBCamera``, ``AmcrestNetworkCamera``, ...) into one telecast feed. One
camera fills the frame; several are tiled in a grid with their names on the
tiles. The feed can be

* watched live as an MJPEG stream on ``stream_port`` (``http://<server>:<stream_port>/stream``)
  or as single JPEG frames from the driver's ``/frame`` route, and
* recorded to a bounded MP4 with ``start(record=True)`` and saved with ``end()``.

Only ``start`` and ``end`` are queued tasks. ``start(record=False)`` opens and
drains the cameras for live viewing without writing video;
``start(record=True)`` also records in the background, up to
``max_recording_seconds`` (300 by default). Reaching the limit closes the
cameras and finalizes the temporary clip; call ``end`` to save it and finish
the telecast before another ``start``.

``end()`` replaces ``ExperimentTelecast_latest.mp4`` under ``AFL_HOME``
(default: ``~/.afl``). ``end(save_to_file="experiment.mp4")`` saves to the
supplied filename instead. Relative filenames resolve under AFL home. A
telecast started without recording does not alter the latest recording.

The driver does not control PTZ or motion tracking: each camera applies its
own configured view when its stream opens (for example
``AmcrestNetworkCamera(motion_tracking=True)`` or ``preset_location=3``).

A camera that drops out is shown as "no signal" and reported in ``status``
and the ``end`` result; the telecast stops when every camera has dropped out.
Recordings contain video only, encoded with the MP4V codec at ``fps``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import http.server
import io
import math
from pathlib import Path
import shutil
import socket
import socketserver
import tempfile
import threading
import time

import lazy_loader as lazy
import numpy as np

from AFL.automation.APIServer.Driver import Driver

LATEST_RECORDING = "ExperimentTelecast_latest.mp4"


def _cv2():
    return lazy.load("cv2", require="AFL-automation[vision]")


def _positive_number(value, name):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return number


@dataclass
class _Feed:
    """One camera of a running telecast."""

    name: str
    camera: object
    capture: object = None
    latest_frame: object = None
    error: str = None
    worker: threading.Thread = None

    @property
    def read_timeout(self):
        return float(getattr(self.camera, "read_timeout_seconds", 5.0))


@dataclass
class _Telecast:
    feeds: list
    tile_size: tuple  # (width, height) of each camera's tile
    grid: tuple  # (columns, rows)
    rate: float  # composite frames per second
    label_tiles: bool = False
    writer: object = None
    temporary_directory: object = None
    frame_limit: int = 0
    deadline: float = 0.0
    frame_count: int = 0
    capped: bool = False
    error: str = None
    started_at: float = field(default_factory=time.monotonic)
    latest_composite: object = None
    stop_event: threading.Event = field(default_factory=threading.Event)
    worker: threading.Thread = None

    @property
    def frame_size(self):
        return self.tile_size[0] * self.grid[0], self.tile_size[1] * self.grid[1]

    @property
    def running(self):
        return not self.stop_event.is_set() and self.worker is not None and self.worker.is_alive()


class _StreamServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class ExperimentTelecastDriver(Driver):
    """Tile one or more cameras into a live feed that can be streamed and recorded.

    Parameters
    ----------
    cameras : dict
        ``{name: camera}``; each camera implements ``open_stream()`` (see
        :mod:`AFL.automation.vision.cameras`). The launcher builds them from
        ``_classname`` entries in the config. Tiles follow the dict order.
    overrides : dict, optional
        Configuration overrides for PersistentConfig.
    """

    defaults = {
        "fps": 30,  # rate of the recorded feed
        "max_recording_seconds": 300,
        "tile_size": [],  # [width, height] per camera tile; blank = first camera's frame size
        "max_feed_width": 1920,  # caps the automatic tile size so the whole feed fits (0 = no cap)
        "label_tiles": True,  # draw camera names when several cameras are tiled
        "stream_port": 5076,  # MJPEG live stream port (0 = no stream server)
        "stream_bind_address": "0.0.0.0",
        "stream_fps": 10,  # live stream (and non-recording feed) rate
        "stream_max_clients": 4,
        "jpeg_quality": 80,
    }

    def __init__(self, cameras, overrides=None, afl_home=None):
        if not isinstance(cameras, dict) or not cameras:
            raise ValueError("cameras must be a non-empty {name: camera} dict")
        for name, camera in cameras.items():
            if isinstance(camera, type) or not callable(getattr(camera, "open_stream", None)):
                raise TypeError(f"Camera {name!r} must be a camera object with open_stream(), got {camera!r}.")
        Driver.__init__(
            self,
            name="ExperimentTelecastDriver",
            defaults=self.gather_defaults(),
            overrides=overrides,
            afl_home=afl_home,
        )
        self.cameras = {str(name): camera for name, camera in cameras.items()}
        self._session = None
        self._session_lock = threading.Lock()
        self._stream_server = None
        self._stream_clients = 0
        self._stream_clients_lock = threading.Lock()

    # ------------------------------------------------------------ composing
    def _tile_size(self, first_frame):
        """Tile ``(width, height)``: configured, else the first camera's frame size capped to ``max_feed_width``."""
        configured = self.config.get("tile_size") or []
        if configured:
            if len(configured) != 2:
                raise ValueError("tile_size must be [width, height]")
            width, height = (int(value) for value in configured)
        else:
            height, width = first_frame.shape[:2]
            columns = math.ceil(math.sqrt(len(self.cameras)))
            max_width = int(self.config.get("max_feed_width") or 0)
            if max_width > 0 and columns * width > max_width:
                scale = max_width / (columns * width)
                width, height = width * scale, height * scale
        # Even dimensions keep video encoders happy.
        width, height = max(2, int(width) // 2 * 2), max(2, int(height) // 2 * 2)
        return width, height

    @staticmethod
    def _fit(cv2, frame, tile):
        """Letterbox ``frame`` into the ``tile`` view, preserving its aspect ratio."""
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        tile_height, tile_width = tile.shape[:2]
        frame_height, frame_width = frame.shape[:2]
        scale = min(tile_width / frame_width, tile_height / frame_height)
        width = min(tile_width, max(1, round(frame_width * scale)))
        height = min(tile_height, max(1, round(frame_height * scale)))
        if (width, height) != (frame_width, frame_height):
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        x, y = (tile_width - width) // 2, (tile_height - height) // 2
        tile[y:y + height, x:x + width] = frame[..., :3]

    @staticmethod
    def _label(cv2, tile, text, origin):
        for color, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(tile, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thickness, cv2.LINE_AA)

    def _compose(self, session):
        """One feed frame from each camera's newest frame."""
        cv2 = _cv2()
        width, height = session.tile_size
        columns, rows = session.grid
        if len(session.feeds) == 1 and session.feeds[0].error is None:
            frame = session.feeds[0].latest_frame
            if frame.ndim == 3 and frame.shape == (height, width, 3):
                return frame
        canvas = np.zeros((rows * height, columns * width, 3), dtype=np.uint8)
        for index, feed in enumerate(session.feeds):
            x, y = (index % columns) * width, (index // columns) * height
            tile = canvas[y:y + height, x:x + width]
            if feed.error is None and feed.latest_frame is not None:
                self._fit(cv2, feed.latest_frame, tile)
            else:
                self._label(cv2, tile, "no signal", (10, height // 2))
            if session.label_tiles:
                self._label(cv2, tile, feed.name, (10, 24))
        return canvas

    # ------------------------------------------------------------- workers
    @staticmethod
    def _read_feed(feed, stop_event):
        """Keep ``feed.latest_frame`` current; owns and releases the capture."""
        try:
            while not stop_event.is_set():
                ok, frame = feed.capture.read()
                if stop_event.is_set():
                    break
                if not ok or frame is None:
                    feed.error = "Camera stream ended or timed out."
                    break
                feed.latest_frame = frame
        except Exception:
            # Backend exceptions can include authenticated stream URLs.
            feed.error = "Camera stream failed while reading."
        finally:
            try:
                feed.capture.release()
            except Exception:
                feed.error = feed.error or "Unable to release the camera stream."

    def _run(self, session):
        """Compose the feed at ``session.rate`` and record it until stopped, capped or all cameras drop out."""
        period = 1.0 / session.rate
        tick = 0
        try:
            while not session.stop_event.is_set():
                if session.writer is not None and (
                    time.monotonic() >= session.deadline or session.frame_count >= session.frame_limit
                ):
                    session.capped = True
                    break
                if all(feed.error for feed in session.feeds):
                    session.error = "; ".join(f"{feed.name}: {feed.error}" for feed in session.feeds) \
                        if len(session.feeds) > 1 else session.feeds[0].error
                    break
                composite = self._compose(session)
                session.latest_composite = composite
                if session.writer is not None:
                    # Follow the wall clock: if composing fell behind, repeat the
                    # frame so playback speed matches real time.
                    due = min(int((time.monotonic() - session.started_at) * session.rate) + 1, session.frame_limit)
                    for _ in range(max(due - session.frame_count, 0)):
                        session.writer.write(composite)
                        session.frame_count += 1
                tick = max(tick + 1, int((time.monotonic() - session.started_at) / period))
                delay = session.started_at + tick * period - time.monotonic()
                if delay > 0:
                    session.stop_event.wait(delay)
        except Exception:
            session.error = "Telecast failed while composing or writing video."
        finally:
            session.stop_event.set()
            deadline = time.monotonic() + max(feed.read_timeout for feed in session.feeds) + 1
            for feed in session.feeds:
                if feed.worker is not None:
                    feed.worker.join(timeout=max(0.0, deadline - time.monotonic()))
            if session.writer is not None:
                try:
                    session.writer.release()
                except Exception:
                    session.error = "Unable to finalize the recording."

    # -------------------------------------------------------------- stream
    def _jpeg(self, frame):
        cv2 = _cv2()
        quality = int(self.config.get("jpeg_quality") or 80)
        ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("Could not encode the telecast frame.")
        return buffer.tobytes()

    def _serve_frame(self, handler):
        session = self._session
        frame = session.latest_composite if session is not None else None
        if frame is None:
            handler.send_error(503, "No telecast running; call start().")
            return
        jpeg = self._jpeg(frame)
        handler.send_response(200)
        handler.send_header("Content-Type", "image/jpeg")
        handler.send_header("Content-Length", str(len(jpeg)))
        handler.send_header("Cache-Control", "no-store")
        handler.end_headers()
        handler.wfile.write(jpeg)

    def _serve_mjpeg(self, handler):
        session = self._session
        if session is None or not session.running:
            handler.send_error(503, "No telecast running; call start().")
            return
        with self._stream_clients_lock:
            if self._stream_clients >= int(self.config.get("stream_max_clients") or 1):
                handler.send_error(503, "Too many telecast viewers.")
                return
            self._stream_clients += 1
        try:
            handler.send_response(200)
            handler.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            handler.send_header("Cache-Control", "no-store")
            handler.send_header("Connection", "close")
            handler.end_headers()
            period = 1.0 / _positive_number(self.config.get("stream_fps") or 10, "stream_fps")
            while session.running:
                if session.latest_composite is not None:
                    jpeg = self._jpeg(session.latest_composite)
                    handler.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                        + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                    handler.wfile.flush()
                session.stop_event.wait(period)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            with self._stream_clients_lock:
                self._stream_clients -= 1

    def _ensure_stream_server(self):
        """Start the MJPEG server once; returns its port, or None if disabled or unavailable."""
        if self._stream_server is not None:
            return self._stream_server.server_address[1]
        port = int(self.config.get("stream_port") or 0)
        if port <= 0:
            return None
        driver = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                path = self.path.split("?", 1)[0].rstrip("/")
                if path in ("", "/stream", "/stream.mjpg"):
                    driver._serve_mjpeg(self)
                elif path in ("/frame", "/frame.jpg"):
                    driver._serve_frame(self)
                else:
                    self.send_error(404, "Use /stream or /frame.")

        try:
            server = _StreamServer((str(self.config.get("stream_bind_address") or "0.0.0.0"), port), Handler)
        except OSError as exc:
            self.log_warning(f"Telecast stream server could not listen on port {port}: {exc}")
            return None
        threading.Thread(target=server.serve_forever, name="ExperimentTelecastStream", daemon=True).start()
        self._stream_server = server
        return server.server_address[1]

    def stream_url(self, port):
        """Return the live MJPEG URL; a wildcard bind is reported with this computer's hostname."""
        host = str(self.config.get("stream_bind_address") or "0.0.0.0")
        if host in ("0.0.0.0", "::"):
            host = socket.gethostname()
        elif ":" in host:
            host = f"[{host}]"
        return f"http://{host}:{port}/stream"

    # -------------------------------------------------------------- tasks
    @Driver.queued()
    def start(self, record=False):
        """Open every camera and start the feed; set ``record=True`` to also record it.

        Returns after each camera's first frame arrives. An existing telecast
        must be ended first, even if its recording has already reached the time
        limit.
        """
        if not isinstance(record, bool):
            raise ValueError("record must be a boolean")
        with self._session_lock:
            if self._session is not None:
                raise RuntimeError("Call end() before starting another telecast.")
            fps = _positive_number(self.config["fps"], "fps")
            rate = fps if record else min(fps, _positive_number(self.config["stream_fps"], "stream_fps"))
            max_seconds = (
                _positive_number(self.config["max_recording_seconds"], "max_recording_seconds") if record else None
            )
            frame_limit = int(max_seconds * fps) if record else 0
            if record and frame_limit < 1:
                raise ValueError("max_recording_seconds must allow at least one video frame")

            feeds = [_Feed(name, camera) for name, camera in self.cameras.items()]
            session = None
            try:
                for feed in feeds:
                    try:
                        feed.capture = feed.camera.open_stream()
                    except Exception as exc:
                        raise RuntimeError(f"Unable to open camera {feed.name!r}: {exc}") from None
                    try:
                        ok, frame = feed.capture.read()
                    except Exception:
                        ok, frame = False, None
                    if not ok or frame is None:
                        raise RuntimeError(f"Camera {feed.name!r} returned no frames.")
                    feed.latest_frame = frame

                columns = math.ceil(math.sqrt(len(feeds)))
                session = _Telecast(
                    feeds,
                    tile_size=self._tile_size(feeds[0].latest_frame),
                    grid=(columns, math.ceil(len(feeds) / columns)),
                    rate=rate,
                    label_tiles=len(feeds) > 1 and bool(self.config.get("label_tiles", True)),
                )
                session.latest_composite = self._compose(session)
                if record:
                    cv2 = _cv2()
                    session.frame_limit = frame_limit
                    session.temporary_directory = tempfile.TemporaryDirectory(prefix="telecast-", dir=str(self.path))
                    session.writer = cv2.VideoWriter(
                        str(Path(session.temporary_directory.name) / "recording.mp4"),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        session.frame_size,
                    )
                    if not session.writer.isOpened():
                        raise RuntimeError("OpenCV could not open an MP4 video writer.")
                    session.writer.write(session.latest_composite)
                    session.frame_count = 1
                session.started_at = time.monotonic()
                session.deadline = session.started_at + (max_seconds or 0)

                for feed in feeds:
                    feed.worker = threading.Thread(
                        target=self._read_feed, args=(feed, session.stop_event),
                        name=f"ExperimentTelecast-{feed.name}", daemon=True,
                    )
                    feed.worker.start()
                session.worker = threading.Thread(target=self._run, args=(session,),
                                                  name="ExperimentTelecast", daemon=True)
                session.worker.start()
                self._session = session
            except Exception:
                self._abort_start(feeds, session)
                raise
            stream_port = self._ensure_stream_server()
            if record and stream_port is not None:
                self.log_info(f"Telecast recording started; live stream at {self.stream_url(stream_port)}")
            return {
                "started": True,
                "recording": record,
                "max_recording_seconds": max_seconds,
                "cameras": list(self.cameras),
                "frame_size": list(session.frame_size),
                "stream_port": stream_port,
            }

    def _abort_start(self, feeds, session):
        """Undo a failed ``start``: stop threads, release cameras and writer."""
        if session is not None:
            session.stop_event.set()
        for feed in feeds:
            if feed.worker is not None:
                feed.worker.join(timeout=feed.read_timeout + 1)  # the reader releases its capture
            elif feed.capture is not None:
                try:
                    feed.capture.release()
                except Exception:
                    pass
        if session is None:
            return
        if session.writer is not None:
            try:
                session.writer.release()
            except Exception:
                pass
        if session.temporary_directory is not None:
            session.temporary_directory.cleanup()

    @staticmethod
    def _save_video(source, destination):
        """Replace a destination only after a complete copy, including across disks."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            prefix=".telecast-", suffix=".mp4", dir=str(destination.parent), delete=False
        ) as temporary_file:
            staging_path = Path(temporary_file.name)
        try:
            shutil.copyfile(source, staging_path)
            staging_path.replace(destination)
        finally:
            staging_path.unlink(missing_ok=True)

    @Driver.queued()
    def end(self, save_to_file=None):
        """Stop the telecast, saving a recording to the latest file or a chosen MP4.

        A recording is saved even if cameras disconnected; ``error`` and
        ``camera_errors`` in the result describe that interruption. A failed
        save leaves the stopped telecast available so ``end`` can be retried
        with another destination.
        """
        with self._session_lock:
            session = self._session
            if session is None:
                return {"started": False, "recording": False, "saved": False, "path": None}
            destination = None
            if save_to_file is not None:
                if session.writer is None:
                    raise ValueError("This telecast has no recording; use start(record=True) to record.")
                destination = Path(save_to_file).expanduser()
                if destination.suffix.lower() != ".mp4":
                    raise ValueError("save_to_file must be an MP4 filename ending in .mp4")
                if not destination.is_absolute():
                    destination = self.path / destination
            elif session.writer is not None:
                destination = self.path / LATEST_RECORDING

            session.stop_event.set()
            if session.worker is not None:
                read_timeout = max(feed.read_timeout for feed in session.feeds)
                session.worker.join(timeout=read_timeout + 3)
                if session.worker.is_alive():
                    raise RuntimeError("Telecast is still stopping; retry end() after the camera timeouts.")
            if destination is not None:
                source = Path(session.temporary_directory.name) / "recording.mp4"
                if not source.is_file() or source.stat().st_size == 0:
                    raise RuntimeError("The telecast did not produce an MP4 file.")
                self._save_video(source, destination)
            fps = float(self.config["fps"])
            result = {
                "started": False,
                "recording": False,
                "saved": destination is not None,
                "path": str(destination) if destination is not None else None,
                "frame_count": session.frame_count,
                "duration_seconds": session.frame_count / fps if session.writer is not None else 0,
                "capped": session.capped,
                "error": session.error,
                "camera_errors": {feed.name: feed.error for feed in session.feeds if feed.error},
            }
            if session.temporary_directory is not None:
                session.temporary_directory.cleanup()
            self._session = None
            return result

    # ------------------------------------------------------------ queries
    @Driver.unqueued(render_hint="precomposed_jpeg")
    def frame(self, **kwargs):
        """Latest telecast frame as a JPEG (open ``/frame`` on this server in a browser)."""
        session = self._session
        if session is None or session.latest_composite is None:
            raise RuntimeError("No telecast running; call start().")
        return io.BytesIO(self._jpeg(session.latest_composite))

    @Driver.unqueued()
    def status(self, **kwargs):
        """Telecast state: running/recording, frame count, per-camera errors and the stream port."""
        session = self._session
        port = self._stream_server.server_address[1] if self._stream_server is not None else None
        if session is None:
            return {"running": False, "recording": False, "cameras": list(self.cameras), "stream_port": port}
        return {
            "running": session.running,
            "recording": session.writer is not None and session.running,
            "cameras": list(self.cameras),
            "frame_size": list(session.frame_size),
            "frame_count": session.frame_count,
            "elapsed_seconds": round(time.monotonic() - session.started_at, 1),
            "capped": session.capped,
            "error": session.error,
            "camera_errors": {feed.name: feed.error for feed in session.feeds if feed.error},
            "stream_port": port,
            "stream_path": "/stream",
        }


_DEFAULT_CUSTOM_CONFIG = {
    "_classname": "AFL.automation.vision.ExperimentTelecastDriver.ExperimentTelecastDriver",
    "cameras": {
        "amcrest": {
            "_classname": "AFL.automation.vision.cameras.AmcrestNetworkCamera",
            # Set the real host/credentials in private configuration.
            "host": "",
            "username": "",
            "password": "",
        },
    },
    "overrides": {"max_recording_seconds": 300, "fps": 30},
}

if __name__ == "__main__":
    from AFL.automation.shared.launcher import *
