"""Shared camera sessions, worker lifecycle, and MP4 recording infrastructure.

CameraSession owns worker state; VideoRecording owns the writer, recording
limits, accounting, finalization, and publication. The functions below validate
common arguments and build shared capability, status, and start/end results.
USB and RTSP drivers supply frames and retain responsibility for opening
cameras, frame acquisition, and hardware-specific cleanup.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
import uuid


def positive_number(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite positive number") from None
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return number


def validate_start(record, use_motion_tracking, *, supports_motion_tracking):
    for name, value in (("record", record), ("use_motion_tracking", use_motion_tracking)):
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be a boolean")
    if use_motion_tracking and not supports_motion_tracking:
        raise ValueError("This camera does not support motion tracking")


def recording_settings(fps, maximum, *, allow_unlimited=True):
    fps = positive_number(fps, "fps")
    if maximum is not None or not allow_unlimited:
        maximum = positive_number(maximum, "max_recording_seconds")
        frames = maximum * fps
        if not math.isfinite(frames) or int(frames) < 1:
            raise ValueError("max_recording_seconds must allow at least one video frame")
    return fps, maximum


def camera_capabilities(*, browser_viewing, motion_tracking):
    return {"recording": True, "video_format": "mp4", "browser_viewing": browser_viewing,
            "motion_tracking": motion_tracking}


def worker_running(worker, stop_event):
    return bool(worker and worker.is_alive() and not stop_event.is_set())


def stop_worker(worker, stop_event, timeout, message, *, notify=None):
    """Signal a worker, wake any frame waiters, and retain it on timeout."""
    stop_event.set()
    if notify is not None:
        notify()
    if worker is not None:
        # A failed Thread.start() leaves a worker that cannot be joined.
        if worker.ident is not None or worker.is_alive():
            worker.join(timeout=timeout)
        if worker.is_alive():
            raise RuntimeError(message)


def camera_status(*, connected, recording, pending_finalization, error, last_recording, **extra):
    return {"connected": bool(connected), "recording": dict(recording) if recording is not None else None,
            "pending_finalization": bool(pending_finalization), "error": error,
            "last_recording": dict(last_recording) if last_recording is not None else None, **extra}


def start_result(record, maximum, use_motion_tracking):
    return {"started": True, "recording": record, "max_recording_seconds": maximum,
            "use_motion_tracking": use_motion_tracking}


def end_destination(home, name, save_to_file, *, has_recording):
    if save_to_file is not None:
        if not has_recording:
            raise ValueError("This session has no recording; use start(record=True) to record")
        destination = Path(save_to_file).expanduser()
        if destination.suffix.lower() != ".mp4":
            raise ValueError("save_to_file must be an MP4 filename ending in .mp4")
        return destination if destination.is_absolute() else Path(home) / destination
    return Path(home) / f"{name}_latest.mp4" if has_recording else None


def end_result(recording=None, destination=None, *, error=None, empty=False):
    result = {"started": False, "recording": False, "saved": destination is not None,
              "path": str(destination) if destination is not None else None}
    if not empty:
        result.update(frame_count=recording.frame_count if recording else 0,
                      duration_seconds=recording.duration_seconds if recording else 0,
                      capped=recording.capped if recording else False,
                      error=error if error is not None else recording.error if recording else None)
    return result


@dataclass
class CameraSession:
    """Common session state, separate from a driver's capture implementation."""

    recording: VideoRecording = None
    worker: threading.Thread = None
    stop_event: threading.Event = field(default_factory=threading.Event)
    error: str = None

    @property
    def connected(self):
        return worker_running(self.worker, self.stop_event)

    def stop(self, timeout, message):
        stop_worker(self.worker, self.stop_event, timeout, message)


class FrameSizeChanged(RuntimeError):
    """A frame no longer matches the dimensions used to open the writer."""


@dataclass
class VideoRecording:
    """A disk-backed MP4 writer whose finalized clip survives failed publication."""

    partial: Path
    fps: float
    frame_shape: tuple
    writer: object
    max_seconds: float = None
    path: Path = None
    started: float = field(default_factory=time.monotonic)
    frame_count: int = 0
    capped: bool = False
    error: str = None
    fatal_error: str = None
    saved: bool = False
    finalized: bool = False
    result: dict = field(default_factory=dict)

    @classmethod
    def open(cls, opencv, directory, name, frame, fps, maximum=None, *, path=None):
        fps, maximum = recording_settings(fps, maximum)
        partial = Path(directory) / f".{name}.{uuid.uuid4().hex}.partial.mp4"
        writer = None
        try:
            writer = opencv.VideoWriter(str(partial), opencv.VideoWriter_fourcc(*"mp4v"), fps,
                                        (frame.shape[1], frame.shape[0]))
            if not writer.isOpened():
                raise RuntimeError("Cannot open MP4 writer; check OpenCV codec support and output directory")
            recording = cls(partial, fps, frame.shape, writer, maximum, path)
            recording.write(frame)
            recording.started = time.monotonic()
            return recording
        except Exception:
            try:
                if writer is not None:
                    writer.release()
            finally:
                partial.unlink(missing_ok=True)
            raise

    @property
    def duration_seconds(self):
        return self.frame_count / self.fps

    @property
    def elapsed_seconds(self):
        return time.monotonic() - self.started

    @property
    def deadline(self):
        return self.started + self.max_seconds if self.max_seconds is not None else math.inf

    def reached_limit(self):
        limit = int(self.max_seconds * self.fps) if self.max_seconds is not None else math.inf
        if time.monotonic() >= self.deadline or self.frame_count >= limit:
            self.capped = True
        return self.capped

    def wait_timeout(self, timeout):
        return min(timeout, max(0, self.deadline - time.monotonic()))

    def write(self, frame):
        if frame.shape != self.frame_shape:
            raise FrameSizeChanged("Camera frame dimensions changed during recording.")
        self.writer.write(frame)
        self.frame_count += 1

    def snapshot(self, *, recording, error=None):
        error = error if error is not None else self.error
        return {"recording": recording, "filename": self.path.name if self.path else None,
                "path": str(self.path) if self.path else None, "frame_count": self.frame_count,
                "duration_seconds": self.duration_seconds, "capped": self.capped,
                "error": error, "completed": self.saved and error is None, "saved": self.saved}

    def finalize(self):
        if not self.finalized:
            self.writer.release()
            self.finalized = True
        source = self.path if self.saved else self.partial
        if not source.is_file() or source.stat().st_size == 0:
            raise RuntimeError("Video writer produced no file")

    def cleanup(self):
        self.partial.unlink(missing_ok=True)

    def save(self, destination):
        if not self.saved:
            self.finalize()
        save_video(self.path if self.saved else self.partial, destination)
        self.saved, self.path = True, Path(destination)
        self.cleanup()

    def publish(self):
        """Publish a legacy recording without overwriting a raced destination."""
        if not self.saved:
            self.finalize()
            os.link(self.partial, self.path)
            self.saved = True
        self.cleanup()


def save_video(source, destination):
    """Atomically replace a destination, including when source is on another disk."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix='.afl-video-', suffix='.mp4', dir=destination.parent, delete=False
    ) as staging:
        staging_path = Path(staging.name)
    try:
        shutil.copyfile(source, staging_path)
        staging_path.replace(destination)
    finally:
        staging_path.unlink(missing_ok=True)
