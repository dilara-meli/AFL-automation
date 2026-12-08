"""Start and end Amcrest RTSP sessions, with optional bounded MP4 recording."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import shutil
import tempfile
import threading
import time
from urllib.parse import quote

import lazy_loader as lazy
import requests
from requests.auth import HTTPDigestAuth

from AFL.automation.APIServer.Driver import Driver


class _MotionTracking:
    """Temporarily select the camera's native tracking mode over its HTTP API."""

    def __init__(self, url, username, password, channel, timeout):
        self.url = url
        self.key = f"LeSmartTrack[{channel - 1}].Enable"
        self.timeout = timeout
        self.restore_pending = False
        self.client = requests.Session()
        self.client.trust_env = False
        self.client.auth = HTTPDigestAuth(username, password)
        try:
            text = self._request({"action": "getConfig", "name": "LeSmartTrack"})
            values = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
            original = values.get(f"table.{self.key}", "").strip().lower()
            if original not in ("true", "false"):
                raise RuntimeError("Camera does not expose the LeSmartTrack motion-tracking setting.")
            self.original_enabled = original == "true"
        except Exception:
            self.client.close()
            raise

    def _request(self, parameters):
        try:
            response = self.client.get(self.url, params=parameters, timeout=self.timeout)
            response.raise_for_status()
        except requests.RequestException:
            raise RuntimeError(
                "Unable to control camera motion tracking. Check the HTTP connection "
                "and camera-account configuration permissions."
            ) from None
        return response.text

    def _write(self, enabled):
        text = self._request({"action": "setConfig", self.key: str(enabled).lower()})
        if text.strip() != "OK":
            raise RuntimeError("Camera rejected the motion-tracking setting.")

    def apply(self, enabled):
        if enabled != self.original_enabled:
            # A timed-out request can still have changed the camera setting.
            self.restore_pending = True
            self._write(enabled)

    def restore(self):
        if self.restore_pending:
            self._write(self.original_enabled)
            self.restore_pending = False
        self.client.close()


@dataclass
class _CameraSession:
    capture: object
    read_timeout_ms: int
    frame_shape: tuple
    writer: object = None
    temporary_directory: object = None
    fps: float = 0.0
    frame_limit: int = 0
    deadline: float = 0.0
    frame_count: int = 0
    capped: bool = False
    error: str = None
    stop_event: threading.Event = field(default_factory=threading.Event)
    worker: threading.Thread = None
    motion_tracking: _MotionTracking = None


class AmcrestNetworkCamera(Driver):
    """Open an Amcrest camera and optionally record its video stream.

    Only ``start`` and ``end`` are camera tasks. ``start(record=False)`` opens
    and drains the stream without writing video; ``start(record=True)`` records
    in the background, up to ``max_recording_seconds`` (300 by default).
    Reaching the limit closes the camera and finalizes the temporary clip;
    call ``end`` to save it and finish the session before another ``start``.

    ``end()`` replaces ``AmcrestNetworkCamera_latest.mp4`` under ``AFL_HOME``
    (default: ``~/.afl``). ``end(save_to_file="experiment.mp4")`` saves to the
    supplied filename instead. Relative filenames resolve under AFL home.
    A session started without recording does not alter the latest recording.

    ``start(use_motion_tracking=True)`` enables the camera's native tracking
    for the session. It defaults to false. The previous camera setting is
    restored when the session closes, including on the recording time limit.

    Install ``AFL-automation[vision]`` for OpenCV with its FFmpeg backend.
    Set ``host``, ``username`` and ``password`` in private configuration, never
    in the driver source. Construction does not connect to the camera.
    Recordings contain video only, encoded with the MP4V codec.
    """

    defaults = {
        "host": "",
        "port": 554,
        "username": "",
        "password": "",
        "channel": 1,
        "subtype": 0,
        "max_recording_seconds": 300,
        "fps": 30,
        "open_timeout_ms": 10_000,
        "read_timeout_ms": 3_000,
        "http_scheme": "http",
        "http_port": 80,
        "http_timeout_seconds": 5,
    }

    def __init__(self, overrides=None, afl_home=None):
        Driver.__init__(
            self,
            name="AmcrestNetworkCamera",
            defaults=self.gather_defaults(),
            overrides=overrides,
            afl_home=afl_home,
        )
        self._session = None
        self._session_lock = threading.Lock()

    def _rtsp_url(self):
        host = str(self.config["host"]).strip()
        if not host or any(character in host for character in "/?#@"):
            raise ValueError("host must be the camera hostname or IP address, without http://")
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        port = int(self.config["port"])
        channel = int(self.config["channel"])
        subtype = int(self.config["subtype"])
        if not 1 <= port <= 65535 or channel < 1 or subtype not in (0, 1):
            raise ValueError("Use port 1-65535, channel >= 1, and subtype 0 (main) or 1 (substream)")
        username = quote(str(self.config["username"]), safe="")
        password = quote(str(self.config["password"]), safe="")
        credentials = f"{username}:{password}@" if username or password else ""
        return (
            f"rtsp://{credentials}{host}:{port}/cam/realmonitor"
            f"?channel={channel}&subtype={subtype}"
        )

    def _motion_tracking_control(self):
        scheme = self.config["http_scheme"]
        port = int(self.config["http_port"])
        if scheme not in ("http", "https") or not 1 <= port <= 65535:
            raise ValueError("Use http_scheme 'http' or 'https' and http_port 1-65535")
        host = str(self.config["host"]).strip()
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return _MotionTracking(
            f"{scheme}://{host}:{port}/cgi-bin/configManager.cgi",
            str(self.config["username"]),
            str(self.config["password"]),
            int(self.config["channel"]),
            self._positive_number(self.config["http_timeout_seconds"], "http_timeout_seconds"),
        )

    @staticmethod
    def _positive_number(value, name):
        number = float(value)
        if not math.isfinite(number) or number <= 0:
            raise ValueError(f"{name} must be a finite positive number")
        return number

    @staticmethod
    def _release_session(session):
        try:
            if session.writer is not None:
                session.writer.release()
        finally:
            if session.capture is not None:
                session.capture.release()

    def _run_session(self, session):
        try:
            while not session.stop_event.is_set():
                if session.writer is not None and (
                    time.monotonic() >= session.deadline
                    or session.frame_count >= session.frame_limit
                ):
                    session.capped = True
                    break
                ok, frame = session.capture.read()
                if session.stop_event.is_set():
                    break
                if not ok or frame is None:
                    session.error = "Camera stream ended or timed out."
                    break
                if session.writer is not None:
                    if time.monotonic() >= session.deadline:
                        session.capped = True
                        break
                    if frame.shape != session.frame_shape:
                        session.error = "Camera frame dimensions changed during recording."
                        break
                    session.writer.write(frame)
                    session.frame_count += 1
        except Exception:
            # Backend exceptions can include the authenticated RTSP URL.
            session.error = "Camera session failed while reading or writing video."
        finally:
            try:
                self._release_session(session)
            except Exception:
                session.error = "Unable to finalize the camera session."
            if session.motion_tracking is not None:
                try:
                    session.motion_tracking.restore()
                except Exception:
                    self.log_warning("Camera stopped; end() must retry restoring its motion-tracking setting.")

    @Driver.queued()
    def start(self, record=False, use_motion_tracking=False):
        """Open the camera; set ``record=True`` to start a bounded recording.

        Returns after the first frame arrives. An existing session must be
        ended first, even if its recording has already reached the time limit.
        ``use_motion_tracking`` selects native camera tracking for this session.
        """
        if not isinstance(record, bool):
            raise ValueError("record must be a boolean")
        if not isinstance(use_motion_tracking, bool):
            raise ValueError("use_motion_tracking must be a boolean")
        with self._session_lock:
            if self._session is not None:
                raise RuntimeError("Call end() before starting another camera session.")
            url = self._rtsp_url()
            open_timeout_ms = int(self._positive_number(self.config["open_timeout_ms"], "open_timeout_ms"))
            read_timeout_ms = int(self._positive_number(self.config["read_timeout_ms"], "read_timeout_ms"))
            if min(open_timeout_ms, read_timeout_ms) < 1:
                raise ValueError("Camera timeouts must be at least one millisecond")
            max_seconds = (
                self._positive_number(self.config["max_recording_seconds"], "max_recording_seconds")
                if record else None
            )
            fps = self._positive_number(self.config["fps"], "fps") if record else None
            frame_limit = int(max_seconds * fps) if record else 0
            if record and frame_limit < 1:
                raise ValueError("max_recording_seconds must allow at least one video frame")
            cv2 = lazy.load("cv2", require="AFL-automation[vision]")
            capture = None
            session = None
            try:
                try:
                    capture = cv2.VideoCapture(
                        url,
                        cv2.CAP_FFMPEG,
                        [
                            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, open_timeout_ms,
                            cv2.CAP_PROP_READ_TIMEOUT_MSEC, read_timeout_ms,
                        ],
                    )
                    if not capture.isOpened():
                        raise RuntimeError
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        raise RuntimeError
                except Exception:
                    raise RuntimeError(
                        "Unable to read the camera. Check the host, RTSP credentials, "
                        "port and OpenCV FFmpeg support."
                    ) from None

                session = _CameraSession(capture, read_timeout_ms, frame.shape)
                session.motion_tracking = self._motion_tracking_control()
                session.motion_tracking.apply(use_motion_tracking)
                if record:
                    # Amcrest RTSP headers can report 100 FPS for a 30 FPS
                    # stream. Encode at the configured camera rate instead.
                    session.fps = fps
                    session.frame_limit = frame_limit
                    session.temporary_directory = tempfile.TemporaryDirectory(
                        prefix="amcrest-", dir=str(self.path)
                    )
                    session.writer = cv2.VideoWriter(
                        str(Path(session.temporary_directory.name) / "recording.mp4"),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (frame.shape[1], frame.shape[0]),
                    )
                    if not session.writer.isOpened():
                        raise RuntimeError("OpenCV could not open an MP4 video writer.")
                    session.writer.write(frame)
                    session.frame_count = 1
                    session.deadline = time.monotonic() + max_seconds

                session.worker = threading.Thread(
                    target=self._run_session,
                    args=(session,),
                    name="AmcrestNetworkCamera",
                    daemon=True,
                )
                session.worker.start()
                self._session = session
            except Exception:
                if session is not None:
                    try:
                        self._release_session(session)
                    finally:
                        try:
                            if session.motion_tracking is not None:
                                session.motion_tracking.restore()
                        except Exception:
                            # Keep the stopped session available for end() to
                            # retry restoration after a failed startup.
                            self._session = session
                            raise RuntimeError(
                                "Camera startup failed and motion tracking could not be restored; retry end()."
                            ) from None
                        if session.temporary_directory is not None:
                            session.temporary_directory.cleanup()
                elif capture is not None:
                    capture.release()
                raise
            return {
                "started": True,
                "recording": record,
                "max_recording_seconds": max_seconds,
                "use_motion_tracking": use_motion_tracking,
            }

    @staticmethod
    def _save_video(source, destination):
        """Replace a destination only after a complete copy, including across disks."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            prefix=".amcrest-", suffix=".mp4", dir=str(destination.parent), delete=False
        ) as temporary_file:
            staging_path = Path(temporary_file.name)
        try:
            shutil.copyfile(source, staging_path)
            staging_path.replace(destination)
        finally:
            staging_path.unlink(missing_ok=True)

    @Driver.queued()
    def end(self, save_to_file=None):
        """Stop the session, saving a recording to the latest file or a chosen MP4.

        A recording is saved even if the camera disconnected; ``error`` in the
        result describes that interruption. A failed save leaves the stopped
        session available so ``end`` can be retried with another destination.
        """
        with self._session_lock:
            session = self._session
            if session is None:
                return {"started": False, "recording": False, "saved": False, "path": None}
            destination = None
            if save_to_file is not None:
                if session.writer is None:
                    raise ValueError("This session has no recording; use start(record=True) to record.")
                destination = Path(save_to_file).expanduser()
                if destination.suffix.lower() != ".mp4":
                    raise ValueError("save_to_file must be an MP4 filename ending in .mp4")
                if not destination.is_absolute():
                    destination = self.path / destination
            elif session.writer is not None:
                destination = self.path / "AmcrestNetworkCamera_latest.mp4"

            session.stop_event.set()
            if session.worker is not None:
                tracking_timeout = session.motion_tracking.timeout if session.motion_tracking is not None else 0
                session.worker.join(timeout=session.read_timeout_ms / 1000 + 4 * tracking_timeout + 2)
                if session.worker.is_alive():
                    raise RuntimeError("Camera is still stopping; retry end() after the camera timeouts.")
            if session.motion_tracking is not None and session.motion_tracking.restore_pending:
                session.motion_tracking.restore()
            if destination is not None:
                source = Path(session.temporary_directory.name) / "recording.mp4"
                if not source.is_file() or source.stat().st_size == 0:
                    raise RuntimeError("The camera did not produce an MP4 file.")
                self._save_video(source, destination)
            result = {
                "started": False,
                "recording": False,
                "saved": destination is not None,
                "path": str(destination) if destination is not None else None,
                "frame_count": session.frame_count,
                "duration_seconds": session.frame_count / session.fps if session.fps else 0,
                "capped": session.capped,
                "error": session.error,
            }
            if session.temporary_directory is not None:
                session.temporary_directory.cleanup()
            self._session = None
            return result


if __name__ == "__main__":
    from AFL.automation.shared.launcher import *
