Amcrest camera recording
========================

``AmcrestNetworkCamera`` has two camera tasks: ``start`` and ``end``. It uses
the camera's RTSP video stream through OpenCV's FFmpeg backend. Install the
vision extra if OpenCV is not already available::

    pip install 'AFL-automation[vision]'

Private configuration
---------------------

Create a private JSON file in your deployment configuration folder, such as
``afl-configs/amcrest-camera.json``. Replace the placeholders locally with the
camera's hostname and camera-account credentials:

.. code-block:: json

    {
      "_classname": "AFL.automation.vision.AmcrestNetworkCamera.AmcrestNetworkCamera",
      "overrides": {
        "host": "camera.example.invalid",
        "username": "CAMERA_USERNAME",
        "password": "CAMERA_PASSWORD",
        "max_recording_seconds": 300,
        "fps": 30
      }
    }

``host`` is just the hostname or IP address, without ``http://`` or a trailing
slash. RTSP defaults to port 554, channel 1 and subtype 0 (the main stream).
If needed, set ``port``, ``channel`` or ``subtype`` in ``overrides``; subtype 1
selects the substream. The camera must have RTSP enabled and the account must
have permission to view its stream and change camera configuration. Special characters in credentials are
escaped automatically.

Restrict the private file's permissions and exclude it from version control::

    chmod 600 afl-configs/amcrest-camera.json

Add ``amcrest-camera.json`` to that folder's ``.gitignore``. Share only the
file's location when asking for connection testing. The AFL launcher also
stores resolved configuration under AFL home; keep that directory private.

Launch with your private file and a free HTTP port::

    python -m AFL.automation.vision.AmcrestNetworkCamera \
        --config afl-configs/amcrest-camera.json --port 5009

Recording
---------

Through an AFL API client connected to this driver:

.. code-block:: python

    client.enqueue(task_name="start", record=True, use_motion_tracking=True)
    # Perform the experiment while recording runs in the background.
    client.enqueue(task_name="end")

``start()`` defaults to ``record=False``: it opens and reads the camera stream
without recording. ``end()`` closes that session without changing the previous
recording. To record, explicitly supply ``record=True``.

Motion tracking
---------------

``start(use_motion_tracking=True)`` enables the camera's built-in motion
tracking. The default is ``False``, which disables tracking for the camera
session. The option works independently of ``record``: tracking can be used
without recording, or a recording can be made with tracking disabled.

The driver reads and updates ``LeSmartTrack[channel - 1].Enable`` using the
camera's HTTP configuration API with digest authentication. It restores the
previous setting when ``end`` closes the session, the recording reaches its
duration cap, or the stream fails. If restoration fails, the stopped session
is retained so ``end`` can retry; a startup failure also rolls back tracking.
Requests whose replies time out are rolled back even if the camera may have
already applied the setting.

The HTTP API defaults to ``http_scheme="http"`` and ``http_port=80``. Set
those keys in private ``overrides`` for HTTPS or a nonstandard port. HTTP
requests use ``http_timeout_seconds`` (5 by default). This is separate from
the RTSP port. The account must have permission to change ``LeSmartTrack``;
unsupported cameras or rejected changes produce an error rather than starting
with the wrong tracking mode.

Recording limits and saved files
--------------------------------

A recording is capped at ``max_recording_seconds`` (300 seconds by default).
The camera closes automatically at the cap, retaining the clip until ``end``.
The cap applies to both elapsed capture time and encoded video duration. It
retains the beginning of the session, up to that limit. Call ``end`` before
starting the next session, including after the cap has been reached.

With ``save_to_file=None`` (the default), ``end`` saves the recording to
``AmcrestNetworkCamera_latest.mp4`` in AFL home, replacing the previous clip.
AFL home uses ``AFL_HOME`` when set and otherwise defaults to ``~/.afl``.
To save to a specific MP4 instead:

.. code-block:: python

    client.enqueue(task_name="end", save_to_file="experiment.mp4")

Relative destinations resolve under AFL home; absolute paths are also
accepted. Parent directories are created as needed. Explicit destinations
replace an existing file at that location. The default latest file is updated
only when ``save_to_file`` is omitted or ``None``.

Videos are written incrementally to a temporary file under AFL home rather
than accumulated in memory. ``end`` waits for the camera to close and the MP4
to finalize before saving. The saved video uses MP4V encoding and has no audio.
Set ``fps`` to the frame rate configured on the camera (30 by default).
Amcrest RTSP headers can incorrectly report 100 fps for a camera configured
at 30 fps; the driver uses the explicit configuration to maintain playback
speed. Connection and read timeouts are configurable with
``open_timeout_ms`` (10000) and ``read_timeout_ms`` (3000).

The ``end`` result includes the saved path, frame count, encoded duration,
whether the cap was reached, and any stream error. A disconnected camera can
still produce a saved partial clip. If saving fails, the previous destination
is preserved and the stopped session remains available to retry ``end`` with
another filename.

Named cameras and status
------------------------

Set the constructor's ``name`` when hosting multiple cameras in ``CameraHub``.
The default latest filename is ``<name>_latest.mp4``; the standalone default
remains ``AmcrestNetworkCamera_latest.mp4``. USBWebcam uses the same ``start`` /
``end`` commands and MP4 format. See :doc:`multiple-cameras` for a mixed setup.

``get_camera_status()`` reports cached connection, recording, pending-finalization,
and last-recording state without connecting to hardware.
``get_camera_capabilities()`` identifies MP4 recording and motion-tracking support.
