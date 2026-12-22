Experiment telecast (live camera feed and recording)
====================================================

``ExperimentTelecastDriver`` combines one or more cameras into a single
telecast feed that can be watched live and recorded to MP4. It works with any
camera class in ``AFL.automation.vision.cameras``:

``USBCamera``
    A local OpenCV camera: a USB/V4L device index or path, a stream URL, or a
    still-image file.
``AmcrestNetworkCamera``
    An Amcrest PTZ network camera, read over RTSP through OpenCV's FFmpeg
    backend, with PTZ presets and native motion tracking.

Camera classes are plain objects, not AFL servers. The same classes are used
by ``HawkEyeDriver`` for single-frame visual questions. Install the vision
extra if OpenCV is not already available::

    pip install 'AFL-automation[vision]'

Private configuration
---------------------

Create a private JSON file in your deployment configuration folder, such as
``afl-configs/telecast.json``. Cameras are listed under ``cameras`` by name;
their settings are keyword arguments of the camera class. Replace the
placeholders locally:

.. code-block:: json

    {
      "_classname": "AFL.automation.vision.ExperimentTelecastDriver.ExperimentTelecastDriver",
      "cameras": {
        "amcrest": {
          "_classname": "AFL.automation.vision.cameras.AmcrestNetworkCamera",
          "host": "<CAMERA_HOST>",
          "username": "<CAMERA_USERNAME>",
          "password": "<CAMERA_PASSWORD>"
        },
        "deck": {
          "_classname": "AFL.automation.vision.cameras.USBCamera",
          "camera_index": 0
        }
      },
      "overrides": {
        "max_recording_seconds": 300,
        "fps": 30,
        "stream_port": 5076
      }
    }

For ``AmcrestNetworkCamera``, ``host`` is just the hostname or IP address,
without ``http://`` or a trailing slash. RTSP defaults to ``port`` 554,
``channel`` 1 and ``subtype`` 0 (the main stream; 1 selects the substream).
The HTTP API used for motion tracking and PTZ defaults to ``http_scheme="http"``
and ``http_port`` 80, with ``http_timeout_seconds`` 5. RTSP connection and read
timeouts are ``open_timeout_ms`` (10000) and ``read_timeout_ms`` (3000). The
camera must have RTSP enabled and the account must have permission to view its
stream and change camera configuration. Special characters in credentials are
escaped automatically.

Restrict the private file's permissions and exclude it from version control::

    chmod 600 afl-configs/telecast.json

The AFL launcher also stores resolved configuration under AFL home; keep that
directory private.

Launch with your private file and a free HTTP port::

    python -m AFL.automation.vision.ExperimentTelecastDriver \
        --config afl-configs/telecast.json --port 5075

Watching the feed
-----------------

``start()`` opens every camera. One camera fills the feed; several cameras are
tiled in a grid (two side by side, four as 2x2, ...) with their names on the
tiles (``label_tiles``). Each tile has the first camera's frame size, scaled
down so the whole feed is at most ``max_feed_width`` pixels wide (1920 by
default); set ``tile_size`` to ``[width, height]`` to choose it yourself.
Frames are letterboxed into their tile without distortion.

While a telecast runs, the feed can be watched:

* as an MJPEG stream at ``http://<server>:<stream_port>/stream`` (open it in a
  browser or embed it in an ``<img>`` tag). ``stream_port`` defaults to 5076;
  set it to 0 to disable the stream server. The stream runs at ``stream_fps``
  (10) and serves at most ``stream_max_clients`` (4) viewers. It is
  unauthenticated, like the API server; bind it with ``stream_bind_address``.
* as single JPEG frames at ``http://<server>:<stream_port>/frame`` or the
  driver's own ``/frame`` route on the API port.

The stream server is separate from the API server so a long-lived stream never
blocks queued tasks. ``status`` reports whether the telecast is running or
recording, its frame count and any camera that dropped out.

Recording
---------

Through an AFL API client connected to this driver:

.. code-block:: python

    client.enqueue(task_name="start", record=True)
    # Perform the experiment while recording runs in the background.
    client.enqueue(task_name="end")

``start()`` defaults to ``record=False``: the feed is available to watch but
nothing is recorded, and ``end()`` closes it without changing the previous
recording. To record, explicitly supply ``record=True``.

A recording is capped at ``max_recording_seconds`` (300 seconds by default).
The cameras close automatically at the cap, retaining the clip until ``end``.
Call ``end`` before starting the next telecast, including after the cap has
been reached.

With ``save_to_file=None`` (the default), ``end`` saves the recording to
``ExperimentTelecast_latest.mp4`` in AFL home, replacing the previous clip.
AFL home uses ``AFL_HOME`` when set and otherwise defaults to ``~/.afl``.
To save to a specific MP4 instead:

.. code-block:: python

    client.enqueue(task_name="end", save_to_file="experiment.mp4")

Relative destinations resolve under AFL home; absolute paths are also
accepted. Parent directories are created as needed. Explicit destinations
replace an existing file at that location.

Recordings are written incrementally to a temporary file under AFL home rather
than accumulated in memory, at ``fps`` (30 by default) following the wall
clock: the newest frame of each camera is composed every frame interval, so
playback speed matches real time whatever rate the cameras deliver (Amcrest
RTSP headers can misreport the camera's frame rate; it is not used). The
saved video uses MP4V encoding and has no audio.

The ``end`` result includes the saved path, frame count, encoded duration,
whether the cap was reached, and any errors. A camera that drops out is shown
as "no signal" and listed in ``camera_errors``; the telecast stops, keeping a
partial clip, only when every camera has dropped out (``error``). If saving
fails, the previous destination is preserved and the stopped telecast remains
available to retry ``end`` with another filename.

Motion tracking
---------------

Motion tracking is a camera setting, not a telecast option. Set
``motion_tracking`` on each ``AmcrestNetworkCamera`` in the launch config
(default ``false``):

.. code-block:: json

    "cameras": {
        "deckview": {"_classname": "AFL.automation.vision.cameras.AmcrestNetworkCamera",
                     "host": "<CAMERA_HOST>", "username": "<USER>", "password": "<PASSWORD>",
                     "motion_tracking": true},
        "fixed": {"_classname": "AFL.automation.vision.cameras.AmcrestNetworkCamera",
                  "host": "<CAMERA_HOST>", "username": "<USER>", "password": "<PASSWORD>",
                  "preset_location": 3}
    }

When the camera's stream opens (``open_stream``, used by the telecast) it
writes ``LeSmartTrack[channel - 1].Enable`` through the camera's HTTP
configuration API with digest authentication. A camera with
``preset_location`` instead switches tracking off and moves to that preset, so
it holds a fixed view; ``motion_tracking`` and ``preset_location`` cannot be
combined. The setting is left on the camera after the telecast; the launch
config is the source of truth. A rejected change or preset move fails
``start`` with the camera's name.

PTZ presets
-----------

``AmcrestNetworkCamera.read_frame(preset_location=N)`` (N = 1-25, a preset
saved on the camera) pauses motion tracking, moves the camera to the preset,
waits until it is still, reads a fresh frame and restores tracking. Give
``preset_location`` in the camera's configuration to make it the default for
single-frame readers such as ``HawkEyeDriver``. Moving the camera during a
telecast shows the move in the feed. Set ``return_preset_location`` to the
telecast's view preset in the single-frame reader's camera configuration to
move the camera back after each preset read; otherwise it stays at preset N.

Sharing cameras with HawkEye
----------------------------

The telecast and ``HawkEyeDriver`` can list the same physical cameras, even
when they run as separate servers on the same computer. Each physical camera
has a lock shared by all AFL drivers on the computer (an advisory file lock
under ``AFL_CAMERA_LOCK_DIR``, default ``<tempdir>/afl-camera-locks``; both
servers must see the same directory, so run them as the same user):

* **USB/V4L devices** (``camera_index`` an integer or a ``/dev/...`` path) can
  be streamed by one process only. A running telecast owns the device and
  shares its newest frame every ``publish_interval_seconds`` (0.2 s). A
  HawkEye question during the telecast uses the first frame shared after it
  was asked instead of opening the busy device. Outside a telecast HawkEye
  opens the device itself, and a telecast ``start`` waits up to
  ``lock_timeout_seconds`` (30 s) for a HawkEye read to finish.
* **Amcrest cameras** serve several RTSP readers, so both drivers read video
  at the same time. Preset moves and motion-tracking changes hold the camera
  lock for up to ``lock_timeout_seconds`` (60 s). A telecast that starts
  during a HawkEye preset move waits for the move and its tracking
  restoration before applying the camera's own view settings.
