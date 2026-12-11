"""Start and end Amcrest RTSP sessions, with optional bounded MP4 recording."""

from __future__ import annotations

from dataclasses import dataclass
import threading
from urllib.parse import quote

import lazy_loader as lazy
import requests
from requests.auth import HTTPDigestAuth

from AFL.automation.APIServer.Driver import Driver
from AFL.automation.vision.CameraHelper import (
    CameraSession, FrameSizeChanged, VideoRecording, camera_capabilities, camera_status,
    end_destination, end_result, positive_number, recording_settings, start_result, validate_start,
)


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
class _CameraSession(CameraSession):
    capture: object = None
    read_timeout_ms: int = 0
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

    def __init__(self, overrides=None, afl_home=None, name="AmcrestNetworkCamera"):
        Driver.__init__(
            self,
            name=name,
            defaults=self.gather_defaults(),
            overrides=overrides,
            afl_home=afl_home,
        )
        self._session = None
        self._session_lock = threading.Lock()
        self._last_recording = None

    @Driver.unqueued()
    def get_camera_capabilities(self):
        return camera_capabilities(browser_viewing=False, motion_tracking=True)

    @Driver.unqueued()
    def get_camera_status(self):
        """Describe cached session state without camera I/O."""
        session = self._session
        connected = session.connected if session else False
        recording = (session.recording.snapshot(recording=connected, error=session.error)
                     if session and session.recording else None)
        return camera_status(connected=connected, recording=recording,
                             pending_finalization=session is not None and not connected,
                             error=session.error if session else None, last_recording=self._last_recording)

    def status(self):
        return self.get_camera_status()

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
            positive_number(self.config["http_timeout_seconds"], "http_timeout_seconds"),
        )

    @staticmethod
    def _release_session(session):
        try:
            if session.recording is not None:
                session.recording.finalize()
        finally:
            if session.capture is not None:
                session.capture.release()

    def _run_session(self, session):
        try:
            while not session.stop_event.is_set():
                if session.recording is not None and session.recording.reached_limit():
                    break
                ok, frame = session.capture.read()
                if session.stop_event.is_set():
                    break
                if not ok or frame is None:
                    session.error = "Camera stream ended or timed out."
                    break
                if session.recording is not None:
                    if session.recording.reached_limit():
                        break
                    session.recording.write(frame)
        except FrameSizeChanged as exc:
            session.error = str(exc)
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
        validate_start(record, use_motion_tracking, supports_motion_tracking=True)
        with self._session_lock:
            if self._session is not None:
                raise RuntimeError("Call end() before starting another camera session.")
            url = self._rtsp_url()
            open_timeout_ms = int(positive_number(self.config["open_timeout_ms"], "open_timeout_ms"))
            read_timeout_ms = int(positive_number(self.config["read_timeout_ms"], "read_timeout_ms"))
            if min(open_timeout_ms, read_timeout_ms) < 1:
                raise ValueError("Camera timeouts must be at least one millisecond")
            fps, max_seconds = (recording_settings(self.config["fps"], self.config["max_recording_seconds"],
                                                   allow_unlimited=False) if record else (None, None))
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

                session = _CameraSession(capture=capture, read_timeout_ms=read_timeout_ms)
                session.motion_tracking = self._motion_tracking_control()
                session.motion_tracking.apply(use_motion_tracking)
                if record:
                    # Amcrest RTSP headers can report 100 FPS for a 30 FPS
                    # stream. Encode at the configured camera rate instead.
                    session.recording = VideoRecording.open(cv2, self.path, self.name, frame, fps, max_seconds)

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
                        if session.recording is not None:
                            session.recording.cleanup()
                elif capture is not None:
                    capture.release()
                raise
            return start_result(record, max_seconds, use_motion_tracking)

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
                return end_result(empty=True)
            destination = end_destination(self.path, self.name, save_to_file,
                                          has_recording=session.recording is not None)
            tracking_timeout = session.motion_tracking.timeout if session.motion_tracking is not None else 0
            session.stop(session.read_timeout_ms / 1000 + 4 * tracking_timeout + 2,
                         "Camera is still stopping; retry end() after the camera timeouts.")
            if session.motion_tracking is not None and session.motion_tracking.restore_pending:
                session.motion_tracking.restore()
            if destination is not None:
                session.recording.save(destination)
            result = end_result(session.recording, destination, error=session.error)
            self._session = None
            if result["saved"]:
                self._last_recording = dict(result)
            return result


if __name__ == "__main__":
    from AFL.automation.shared.launcher import *
