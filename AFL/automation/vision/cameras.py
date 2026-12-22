"""Camera classes shared by the AFL vision drivers.

Cameras are plain objects, not AFL drivers. Declare them as ``_classname``
entries in a driver's launch config with their settings as keyword arguments,
e.g. ``{"_classname": "AFL.automation.vision.cameras.USBCamera", "camera_index": 0}``.

Every camera implements the :class:`Camera` interface:

``read_frame()``
    Return one fresh BGR ``numpy`` frame. Used by single-image consumers such
    as ``HawkEyeDriver``.
``open_stream()``
    Open the camera for continuous reading and return an OpenCV-style capture
    with ``read() -> (ok, frame)`` and ``release()``. Used by
    ``ExperimentTelecastDriver`` to build a live feed and recordings. PTZ
    cameras first apply their own view settings (``AmcrestNetworkCamera``:
    ``motion_tracking`` or ``preset_location``), so drivers never manage them.
``motion_tracking_control()``
    For cameras with native motion tracking (``supports_motion_tracking``),
    return a control with ``apply(enabled)`` and ``restore()``.

Install ``AFL-automation[vision]`` for OpenCV with its FFmpeg backend.

Sharing a camera between drivers
--------------------------------
Several drivers, often in separate server processes (for example
``ExperimentTelecastDriver`` recording while ``HawkEyeDriver`` answers a
question), may be configured with the same physical camera. Each physical
camera has one lock shared by all threads and processes on this computer (an
advisory ``flock`` on a file under ``AFL_CAMERA_LOCK_DIR``, default
``<tempdir>/afl-camera-locks``):

* A local USB/V4L device can be streamed by one process only. While a stream
  from ``USBCamera.open_stream`` is open it owns the device and publishes its
  newest frame next to the lock file. ``USBCamera.read_frame`` in any other
  process then returns the first frame published after the request instead
  of opening the busy device. Otherwise it opens the device itself.
* An Amcrest camera serves several RTSP readers, but its PTZ position and
  motion-tracking setting are shared. Preset moves (``read_frame(preset)``)
  and tracking changes (``motion_tracking_control``) hold the camera lock, so
  one driver never pauses, moves or restores tracking in the middle of
  another's change.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from urllib.parse import quote

import lazy_loader as lazy
import requests
from requests.auth import HTTPDigestAuth

try:  # POSIX advisory file locks coordinate drivers in separate processes.
    import fcntl
except ImportError:  # pragma: no cover - other platforms coordinate threads only.
    fcntl = None

PRESET_LOCATIONS = range(1, 26)  # Valid Amcrest PTZ preset numbers.
LOCK_DIRECTORY_ENV = "AFL_CAMERA_LOCK_DIR"
# OpenCV reads FFmpeg demuxer options ("key;value|key;value") from this variable
# each time it opens a capture; it is the only way to choose the RTSP transport.
FFMPEG_CAPTURE_OPTIONS_ENV = "OPENCV_FFMPEG_CAPTURE_OPTIONS"
RTSP_TRANSPORTS = ("tcp", "udp")
_FFMPEG_OPTIONS_GUARD = threading.Lock()
# One thread lock per physical camera; the lock file extends it across processes.
_THREAD_LOCKS = {}
_THREAD_LOCKS_GUARD = threading.Lock()


def _cv2():
    return lazy.load("cv2", require="AFL-automation[vision]")


def _ffmpeg_options_with(name, value):
    """``OPENCV_FFMPEG_CAPTURE_OPTIONS`` plus ``name;value``, unless the user already set ``name`` there."""
    existing = os.environ.get(FFMPEG_CAPTURE_OPTIONS_ENV, "")
    entries = [entry for entry in existing.split("|") if entry]
    if any(entry.split(";", 1)[0].strip() == name for entry in entries):
        return existing
    return "|".join([f"{name};{value}", *entries])


def _lock_directory():
    """Directory holding the per-camera lock files and shared frames."""
    path = Path(os.environ.get(LOCK_DIRECTORY_ENV) or Path(tempfile.gettempdir()) / "afl-camera-locks")
    path.mkdir(parents=True, exist_ok=True)
    return path


class CameraLock:
    """Exclusive use of one physical camera across threads and processes on this computer.

    Parameters
    ----------
    key : str
        Identity of the physical camera (a device path or a network address);
        every camera object for the same camera must build the same key.
    """

    poll_seconds = 0.05

    def __init__(self, key):
        self.key = str(key)
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", self.key).strip("_") or "camera"
        self.path = _lock_directory() / f"{name}.lock"
        self.frame_path = self.path.with_suffix(".frame.jpg")
        with _THREAD_LOCKS_GUARD:
            self._thread_lock = _THREAD_LOCKS.setdefault(self.key, threading.Lock())
        self._file = None

    def __repr__(self):
        return f"CameraLock({self.key!r})"

    def acquire(self, timeout=None):
        """Acquire the lock; return False if ``timeout`` seconds pass first (None waits forever)."""
        deadline = None if timeout is None else time.monotonic() + max(float(timeout), 0.0)
        if not self._thread_lock.acquire(timeout=-1 if deadline is None else max(float(timeout), 0.0)):
            return False
        if fcntl is None:
            return True
        try:
            handle = open(self.path, "a+")
        except Exception:
            self._thread_lock.release()
            raise
        while True:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                self._file = handle
                return True
            except BlockingIOError:
                if deadline is not None and time.monotonic() >= deadline:
                    handle.close()
                    self._thread_lock.release()
                    return False
                time.sleep(self.poll_seconds)
            except Exception:
                handle.close()
                self._thread_lock.release()
                raise

    def release(self):
        """Release a lock acquired by this object."""
        handle, self._file = self._file, None
        try:
            if handle is not None:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                finally:
                    handle.close()
        finally:
            self._thread_lock.release()

    def hold(self, timeout, what):
        """Context manager holding the lock, raising RuntimeError after ``timeout`` seconds."""
        lock = self

        class _Held:
            def __enter__(self):
                if not lock.acquire(timeout):
                    raise RuntimeError(f"Camera {lock.key!r} stayed busy for {timeout:g} s while {what}; "
                                       "another driver is using it.")
                return lock

            def __exit__(self, *exc):
                lock.release()
                return False

        return _Held()

    # ---------------------------------------------------------- shared frames
    def publish(self, frame):
        """Atomically replace the shared newest frame of this camera (best effort)."""
        cv2 = _cv2()
        temporary = self.frame_path.with_name(f".{self.frame_path.name}.{os.getpid()}.{threading.get_ident()}.jpg")
        try:
            if cv2.imwrite(str(temporary), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                os.replace(temporary, self.frame_path)
        finally:
            temporary.unlink(missing_ok=True)

    def shared_frame(self, since_ns):
        """The frame published at or after ``since_ns`` (``time.time_ns()``), else None."""
        try:
            if self.frame_path.stat().st_mtime_ns < since_ns:
                return None
        except FileNotFoundError:
            return None
        return _cv2().imread(str(self.frame_path))

    def discard_frame(self):
        """Remove the shared frame so no reader takes a frame from a closed stream."""
        self.frame_path.unlink(missing_ok=True)


class _SharedCapture:
    """An open device capture that holds its camera lock and publishes frames for other processes."""

    def __init__(self, capture, lock, publish_interval_seconds):
        self._capture = capture
        self._lock = lock
        self._interval = float(publish_interval_seconds)
        self._last_publish = 0.0
        self._released = False

    def __getattr__(self, name):
        return getattr(self._capture, name)

    def read(self):
        ok, frame = self._capture.read()
        now = time.monotonic()
        if ok and frame is not None and self._interval > 0 and now - self._last_publish >= self._interval:
            self._last_publish = now
            try:
                self._lock.publish(frame)
            except Exception:
                pass  # Sharing is best effort; never interrupt the owner's stream.
        return ok, frame

    def release(self):
        if self._released:
            return
        self._released = True
        try:
            self._capture.release()
        finally:
            try:
                self._lock.discard_frame()
            finally:
                self._lock.release()


def _positive_number(value, name):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return number


class Camera:
    """Interface shared by all cameras (see the module docstring)."""

    #: True when ``motion_tracking_control`` returns a native tracking control.
    supports_motion_tracking = False
    #: Longest a single ``read()`` on an open stream is expected to block, in seconds.
    read_timeout_seconds = 5.0

    def read_frame(self):
        """Return one fresh BGR frame."""
        raise NotImplementedError

    def open_stream(self):
        """Return an open capture with ``read() -> (ok, frame)`` and ``release()``."""
        raise NotImplementedError

    def motion_tracking_control(self):
        """Return a control with ``apply(enabled)``/``restore()``, or None when unsupported."""
        return None


class _StillImageStream:
    """Capture-like stream that repeats one still image (for tests and demos)."""

    def __init__(self, frame, fps=30.0):
        self.frame = frame
        self.period = 1.0 / fps

    def isOpened(self):
        return True

    def read(self):
        time.sleep(self.period)
        return True, self.frame.copy()

    def release(self):
        pass


class USBCamera(Camera):
    """A local OpenCV camera: USB/V4L device, stream URL or still-image file.

    ``read_frame`` opens the device only for the duration of the read, so other
    programs can use it in between, and drains ``warmup_delay`` seconds of
    frames so exposure/focus settle and stale buffered frames are discarded.

    A local device (an index or a ``/dev/...`` path) is shared between AFL
    drivers through its :class:`CameraLock` (see the module docstring): an
    ``open_stream`` capture owns the device until released and publishes its
    newest frame every ``publish_interval_seconds``; meanwhile ``read_frame``
    in other threads or processes returns the first frame published after the
    request. Stream URLs are not locked.

    Parameters
    ----------
    camera_index : int or str
        OpenCV index, device path, stream URL, or a still-image file.
    warmup_delay : float
        Seconds to keep reading after opening in ``read_frame``.
    properties : dict, optional
        ``{"CAP_PROP_NAME": value}`` pairs applied after opening.
    publish_interval_seconds : float
        How often an open stream shares its newest frame (0 disables sharing).
    lock_timeout_seconds : float
        Longest wait for the device or a shared frame before raising.
    """

    def __init__(self, camera_index=0, warmup_delay=1.5, properties=None, publish_interval_seconds=0.2,
                 lock_timeout_seconds=30.0):
        self.camera_index = camera_index
        self.warmup_delay = float(warmup_delay)
        self.properties = dict(properties or {})
        self.publish_interval_seconds = float(publish_interval_seconds)
        self.lock_timeout_seconds = _positive_number(lock_timeout_seconds, "lock_timeout_seconds")

    def __repr__(self):
        return f"USBCamera(camera_index={self.camera_index!r})"

    def _source(self):
        src = self.camera_index
        if isinstance(src, str) and src.strip().lstrip("+-").isdigit():
            src = int(src)
        return src

    def _lock(self):
        """The CameraLock of a local device, or None for stream URLs and still images."""
        src = self._source()
        if isinstance(src, int) and not isinstance(src, bool):
            # OpenCV's V4L2 backend maps index N to /dev/videoN; key both spellings alike.
            return CameraLock(f"usb:/dev/video{src}" if os.name == "posix" else f"usb:{src}")
        if isinstance(src, str) and src.startswith("/dev/"):
            return CameraLock(f"usb:{os.path.realpath(src)}")
        return None

    def _open_capture(self, src):
        """Open ``src`` with OpenCV and apply ``properties``."""
        cv2 = _cv2()
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Could not open camera {src!r} (is another program using it?).")
        for prop, value in self.properties.items():
            cap.set(getattr(cv2, prop), value)
        return cap

    @staticmethod
    def _still_image(src):
        """The image at ``src`` if it is a readable image file, else None."""
        cv2 = _cv2()
        if isinstance(src, str) and os.path.isfile(src) and cv2.haveImageReader(src):
            frame = cv2.imread(src)
            if frame is None:
                raise RuntimeError(f"Could not read image file {src!r}.")
            return frame
        return None

    def open_stream(self):
        """Open the camera for continuous reading, owning a local device until ``release()``.

        Waits up to ``lock_timeout_seconds`` while another driver holds the
        device (for example a ``read_frame`` in progress).
        """
        src = self._source()
        still = self._still_image(src)
        if still is not None:
            return _StillImageStream(still)
        lock = self._lock()
        if lock is None:
            return self._open_capture(src)
        if not lock.acquire(self.lock_timeout_seconds):
            raise RuntimeError(f"Could not open camera {src!r}: another driver kept it busy for "
                               f"{self.lock_timeout_seconds:g} s.")
        try:
            capture = self._open_capture(src)
        except BaseException:
            lock.release()
            raise
        return _SharedCapture(capture, lock, self.publish_interval_seconds)

    def read_frame(self):
        """Return the newest BGR frame after draining the warm-up period.

        If another driver is streaming this device, return the first frame it
        shares after this call instead of opening the busy device.
        """
        src = self._source()
        still = self._still_image(src)
        if still is not None:
            return still
        lock = self._lock()
        if lock is None:
            return self._read_device(src)
        requested_ns = time.time_ns()
        deadline = time.monotonic() + self.lock_timeout_seconds
        while True:
            if lock.acquire(timeout=0):
                try:
                    return self._read_device(src)
                finally:
                    lock.release()
            frame = lock.shared_frame(requested_ns)
            if frame is not None:
                return frame
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Camera {src!r} stayed busy for {self.lock_timeout_seconds:g} s and its "
                                   "owner shared no new frame.")
            time.sleep(CameraLock.poll_seconds)

    def _read_device(self, src):
        """Open the device, drain the warm-up period and return its newest frame."""
        cap = self._open_capture(src)
        try:
            frame = None
            deadline = time.monotonic() + self.warmup_delay
            while time.monotonic() < deadline + 5.0:
                ok, img = cap.read()
                if ok:
                    frame = img
                if frame is not None and time.monotonic() >= deadline:
                    break
        finally:
            cap.release()
        if frame is None:
            raise RuntimeError(f"Camera {src!r} returned no frames.")
        return frame


class _MotionTracking:
    """Temporarily select an Amcrest camera's native tracking mode over its HTTP API.

    With a ``lock`` (a :class:`CameraLock`), reading the original setting,
    ``apply`` and ``restore`` each hold the camera lock for up to
    ``lock_timeout`` seconds, so they never interleave with another driver's
    preset move. ``timeout`` is the longest a single call may take, including
    the wait for the lock; HTTP requests time out after ``http_timeout``.
    """

    def __init__(self, url, username, password, channel, timeout, lock=None, lock_timeout=0.0):
        self.url = url
        self.key = f"LeSmartTrack[{channel - 1}].Enable"
        self.http_timeout = timeout
        self.lock = lock
        self.lock_timeout = float(lock_timeout) if lock is not None else 0.0
        self.timeout = self.http_timeout + self.lock_timeout
        self.restore_pending = False
        self.client = requests.Session()
        self.client.trust_env = False
        self.client.auth = HTTPDigestAuth(username, password)
        try:
            with self._held("reading its motion-tracking setting"):
                text = self._request({"action": "getConfig", "name": "LeSmartTrack"})
            values = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
            original = values.get(f"table.{self.key}", "").strip().lower()
            if original not in ("true", "false"):
                raise RuntimeError("Camera does not expose the LeSmartTrack motion-tracking setting.")
            self.original_enabled = original == "true"
        except Exception:
            self.client.close()
            raise

    def _held(self, what):
        if self.lock is None:
            from contextlib import nullcontext

            return nullcontext()
        return self.lock.hold(self.lock_timeout, what)

    def _request(self, parameters):
        try:
            response = self.client.get(self.url, params=parameters, timeout=self.http_timeout)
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
            with self._held("changing its motion tracking"):
                self._write(enabled)

    def restore(self):
        if self.restore_pending:
            with self._held("restoring its motion tracking"):
                self._write(self.original_enabled)
            self.restore_pending = False
        self.client.close()


class AmcrestNetworkCamera(Camera):
    """An Amcrest PTZ network camera: RTSP video, PTZ presets and native motion tracking.

    ``open_stream`` opens the RTSP stream through OpenCV's FFmpeg backend.
    ``read_frame(preset_location=N)`` (N = 1-25, a PTZ preset saved on the
    camera) pauses motion tracking, moves the camera to preset N, waits until
    it is still, grabs a fresh frame and restores tracking. The
    ``preset_location`` argument given at construction is used when no preset
    is passed (None = don't move); ``return_preset_location`` (None = stay)
    is where the camera goes after a preset read. ``motion_tracking_control``
    returns a control that switches the camera's ``LeSmartTrack`` setting and
    restores the previous value.

    ``open_stream`` first applies the camera's configured view (see
    :meth:`apply_view`): with ``preset_location`` set, tracking is switched off
    and the camera moves to that preset; otherwise native tracking is switched
    to ``motion_tracking`` (default ``False``). The two cannot be combined.
    Single-frame ``read_frame`` calls do not change the tracking setting. Preset moves and tracking changes hold the
    camera's :class:`CameraLock` for up to ``lock_timeout_seconds``, so drivers
    sharing the camera (in this or other processes) never interleave them.

    ``rtsp_transport`` (default ``"tcp"``) carries the video as RTP over the
    RTSP TCP connection. Over UDP, OpenCV/FFmpeg drops packets whenever the
    stream is not read for a moment (for example while another camera moves to
    a preset), and FFmpeg prints H.264 errors such as ``error while decoding
    MB 103 9, bytestream -5`` and shows smeared frames. A transport set in
    ``OPENCV_FFMPEG_CAPTURE_OPTIONS`` takes precedence.

    Set ``host``, ``username`` and ``password`` in private configuration, never
    in source. Construction does not connect to the camera.
    """

    supports_motion_tracking = True

    def __init__(
        self,
        host="",
        username="",
        password="",
        port=554,
        channel=1,
        subtype=0,
        open_timeout_ms=10_000,
        read_timeout_ms=3_000,
        rtsp_transport="tcp",
        http_scheme="http",
        http_port=80,
        http_timeout_seconds=5,
        preset_location=None,
        preset_move_timeout_seconds=20,
        preset_poll_seconds=0.25,
        preset_settle_seconds=1.0,
        return_preset_location=None,
        lock_timeout_seconds=60,
        motion_tracking=False,
    ):
        self.host = str(host).strip()
        self.username = str(username)
        self.password = str(password)
        self.port = port
        self.channel = channel
        self.subtype = subtype
        self.open_timeout_ms = open_timeout_ms
        self.read_timeout_ms = read_timeout_ms
        transport = str(rtsp_transport).strip().lower()
        if transport not in RTSP_TRANSPORTS:
            raise ValueError(f"rtsp_transport must be 'tcp' or 'udp', got {rtsp_transport!r}")
        self.rtsp_transport = transport
        self.http_scheme = http_scheme
        self.http_port = http_port
        self.http_timeout_seconds = http_timeout_seconds
        self.preset_location = self._preset_number(preset_location)
        self.preset_move_timeout_seconds = preset_move_timeout_seconds
        self.preset_poll_seconds = preset_poll_seconds
        self.preset_settle_seconds = preset_settle_seconds
        self.return_preset_location = self._preset_number(return_preset_location)
        self.lock_timeout_seconds = _positive_number(lock_timeout_seconds, "lock_timeout_seconds")
        if not isinstance(motion_tracking, bool):
            raise ValueError(f"motion_tracking must be a boolean, got {motion_tracking!r}")
        if motion_tracking and self.preset_location is not None:
            raise ValueError("motion_tracking cannot be combined with preset_location; "
                             "a tracking camera does not stay at a preset.")
        self.motion_tracking = motion_tracking

    def __repr__(self):
        # Never include credentials.
        return f"AmcrestNetworkCamera(host={self.host!r}, channel={self.channel!r})"

    @property
    def read_timeout_seconds(self):
        return _positive_number(self.read_timeout_ms, "read_timeout_ms") / 1000

    # ------------------------------------------------------------- endpoints
    def _bracketed_host(self):
        host = self.host
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return host

    def _rtsp_url(self):
        if not self.host or any(character in self.host for character in "/?#@"):
            raise ValueError("host must be the camera hostname or IP address, without http://")
        port = int(self.port)
        channel = int(self.channel)
        subtype = int(self.subtype)
        if not 1 <= port <= 65535 or channel < 1 or subtype not in (0, 1):
            raise ValueError("Use port 1-65535, channel >= 1, and subtype 0 (main) or 1 (substream)")
        username = quote(self.username, safe="")
        password = quote(self.password, safe="")
        credentials = f"{username}:{password}@" if username or password else ""
        return (
            f"rtsp://{credentials}{self._bracketed_host()}:{port}/cam/realmonitor"
            f"?channel={channel}&subtype={subtype}"
        )

    def _http_url(self, cgi):
        scheme = self.http_scheme
        port = int(self.http_port)
        if scheme not in ("http", "https") or not 1 <= port <= 65535:
            raise ValueError("Use http_scheme 'http' or 'https' and http_port 1-65535")
        return f"{scheme}://{self._bracketed_host()}:{port}/cgi-bin/{cgi}"

    # ---------------------------------------------------------------- stream
    def open_stream(self):
        """Apply the camera's view settings (:meth:`apply_view`), then open the RTSP stream."""
        self.apply_view()
        return self._open_rtsp()

    def apply_view(self):
        """Put the camera in its configured view: pinned at ``preset_location`` or tracking per ``motion_tracking``.

        The setting is left on the camera (not restored afterwards); this
        camera's configuration is the source of truth. Holds the camera lock.
        """
        preset = self.preset_location
        what = f"moving to preset {preset}" if preset is not None else "setting its motion tracking"
        with self._camera_lock().hold(self.lock_timeout_seconds, what):
            tracking = self._tracking()  # Already holding the lock.
            try:
                if preset is not None:
                    tracking.apply(False)
                    self._goto_preset(tracking, preset)
                else:
                    tracking.apply(self.motion_tracking)
            finally:
                tracking.client.close()

    def _open_rtsp(self):
        """Open the RTSP stream without touching PTZ or tracking; returns an OpenCV capture."""
        url = self._rtsp_url()
        open_timeout_ms = int(_positive_number(self.open_timeout_ms, "open_timeout_ms"))
        read_timeout_ms = int(_positive_number(self.read_timeout_ms, "read_timeout_ms"))
        if min(open_timeout_ms, read_timeout_ms) < 1:
            raise ValueError("Camera timeouts must be at least one millisecond")
        cv2 = _cv2()
        capture = None
        try:
            capture = self._video_capture(
                cv2,
                url,
                [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, open_timeout_ms, cv2.CAP_PROP_READ_TIMEOUT_MSEC, read_timeout_ms],
            )
            if not capture.isOpened():
                raise RuntimeError
        except Exception:
            if capture is not None:
                capture.release()
            # Backend exceptions can include the authenticated RTSP URL.
            raise RuntimeError(
                "Unable to read the camera. Check the host, RTSP credentials, "
                "port and OpenCV FFmpeg support."
            ) from None
        return capture

    def _video_capture(self, cv2, url, parameters):
        """Open ``url`` with FFmpeg using ``rtsp_transport``.

        OpenCV only takes FFmpeg options from the environment, so the variable
        is set just for this open (under a lock) and then restored. Without it,
        OpenCV's ``prefer_tcp`` default still lets these cameras fall back to
        UDP.
        """
        with _FFMPEG_OPTIONS_GUARD:
            previous = os.environ.get(FFMPEG_CAPTURE_OPTIONS_ENV)
            os.environ[FFMPEG_CAPTURE_OPTIONS_ENV] = _ffmpeg_options_with("rtsp_transport", self.rtsp_transport)
            try:
                return cv2.VideoCapture(url, cv2.CAP_FFMPEG, parameters)
            finally:
                if previous is None:
                    os.environ.pop(FFMPEG_CAPTURE_OPTIONS_ENV, None)
                else:
                    os.environ[FFMPEG_CAPTURE_OPTIONS_ENV] = previous

    def _read_stream_frame(self):
        """Open the RTSP stream briefly and return one fresh BGR frame."""
        capture = self._open_rtsp()
        try:
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError
        except Exception:
            raise RuntimeError(
                "Unable to read the camera. Check the host, RTSP credentials, "
                "port and OpenCV FFmpeg support."
            ) from None
        finally:
            capture.release()
        return frame

    # ------------------------------------------------------- motion tracking
    def motion_tracking_control(self):
        """A tracking control whose changes hold this camera's lock (see :class:`_MotionTracking`)."""
        return self._tracking(lock=self._camera_lock())

    def _tracking(self, lock=None):
        return _MotionTracking(
            self._http_url("configManager.cgi"),
            self.username,
            self.password,
            int(self.channel),
            _positive_number(self.http_timeout_seconds, "http_timeout_seconds"),
            lock=lock,
            lock_timeout=self.lock_timeout_seconds,
        )

    # ------------------------------------------------------------------- PTZ
    @staticmethod
    def _preset_number(value):
        """Validate a PTZ preset number (1-25); None or blank means no preset."""
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        if isinstance(value, str) and value.strip().isdigit():
            value = int(value.strip())
        elif isinstance(value, float) and value.is_integer():
            value = int(value)
        if isinstance(value, bool) or not isinstance(value, int) or value not in PRESET_LOCATIONS:
            raise ValueError(f"preset_location must be a whole number from 1 to 25, got {value!r}")
        return value

    def _camera_lock(self):
        """The CameraLock shared by every driver using this camera's PTZ and tracking."""
        return CameraLock(f"amcrest:{self.host.lower()}:{int(self.http_port)}:{int(self.channel)}")

    def _ptz(self, tracking, parameters):
        """One ``ptz.cgi`` request through the tracking control's authenticated client."""
        try:
            response = tracking.client.get(
                self._http_url("ptz.cgi"),
                params={"action": parameters.pop("action"), "channel": int(self.channel), **parameters},
                timeout=tracking.http_timeout,
            )
            response.raise_for_status()
        except requests.RequestException:
            raise RuntimeError(
                "Unable to move the camera. Check the HTTP connection and camera-account PTZ permissions."
            ) from None
        return response.text

    def _goto_preset(self, tracking, preset):
        """Move to ``preset`` and return once the camera reports it is idle and its position is steady."""
        text = self._ptz(tracking, {"action": "start", "code": "GotoPreset", "arg1": 0, "arg2": preset, "arg3": 0})
        if text.strip() != "OK":
            raise RuntimeError(f"Camera rejected the move to preset {preset}; is it saved on the camera?")
        poll = _positive_number(self.preset_poll_seconds, "preset_poll_seconds")
        timeout = _positive_number(self.preset_move_timeout_seconds, "preset_move_timeout_seconds")
        deadline = time.monotonic() + timeout
        previous = None
        while True:
            # The camera can report Idle just before it starts moving, so also
            # require two identical position readings in a row.
            time.sleep(poll)
            status = dict(line.split("=", 1) for line in self._ptz(tracking, {"action": "getStatus"}).splitlines()
                          if "=" in line)
            moving = status.get("status.MoveStatus", "Idle").strip().lower() != "idle"
            position = tuple(value.strip() for key, value in sorted(status.items())
                             if key.startswith(("status.Postion", "status.Position")))
            if not moving and position == previous:
                break
            previous = None if moving else position
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Camera did not settle at preset {preset} within {timeout:g} s.")
        time.sleep(float(self.preset_settle_seconds))

    def read_frame(self, preset_location=None):
        """Return one fresh BGR frame, optionally from a PTZ preset.

        Parameters
        ----------
        preset_location : int, optional
            PTZ preset saved on the camera (1-25). Motion tracking is paused,
            the camera moves to the preset and settles, a fresh frame is read
            and tracking is restored. Defaults to the ``preset_location`` given
            at construction; None there means the camera is not moved.

        The whole move holds the camera lock, so another driver's tracking
        change or preset move waits until it finishes. With
        ``return_preset_location`` set, the camera then moves back to that
        preset (for example a telecast's recording view) before tracking is
        restored.
        """
        preset = self.preset_location if preset_location is None else self._preset_number(preset_location)
        if preset is None:
            return self._read_stream_frame()

        with self._camera_lock().hold(self.lock_timeout_seconds, f"moving to preset {preset}"):
            tracking = self._tracking()  # Already holding the lock.
            frame = None
            try:
                tracking.apply(False)
                self._goto_preset(tracking, preset)
                frame = self._read_stream_frame()
                if self.return_preset_location not in (None, preset):
                    self._goto_preset(tracking, self.return_preset_location)
            finally:
                try:
                    tracking.restore()
                except Exception:
                    if frame is not None:
                        raise RuntimeError(f"Read preset {preset}, but could not restore the camera's "
                                           "motion-tracking setting; check it on the camera.") from None
            return frame
