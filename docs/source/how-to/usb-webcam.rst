USB webcam capture and MP4 recording
====================================

USBWebcam uses OpenCV and shares one capture worker between recording, still
images, and browser viewers. Install ``AFL-automation[vision]`` and launch with::

   python -m AFL.automation.vision.USBWebcam

Use the same session commands as AmcrestNetworkCamera:

.. code-block:: python

   client.enqueue(task_name="start", record=True)
   # Run the experiment while recording continues.
   client.enqueue(task_name="end", save_to_file="experiment.mp4")

``start()`` defaults to ``record=False`` and enables shared live viewing without
writing video. Open ``/camera_view`` after starting. ``end()`` stops recording,
disconnects viewers, and closes capture. Call it before starting another session.
``use_motion_tracking=True`` is unsupported and fails before opening hardware.

Recordings contain video only, encoded as MP4V in an MP4 container.
``end()`` replaces ``<camera-name>_latest.mp4`` under AFL home. Explicit destinations
must end in ``.mp4``; relative paths resolve under AFL home, absolute paths are
accepted, and existing destinations are replaced after a complete staged copy.
Sessions without recording leave previous clips untouched.

``max_recording_seconds`` defaults to ``None`` (unlimited). Set a positive value
to cap elapsed and encoded duration. At the cap, capture closes and the temporary
clip is finalized; call ``end()`` to save it. A disconnected camera can produce
a saved partial clip with an ``error`` in the result. Failed publication retains
the clip so ``end(save_to_file=...)`` can be retried.

``get_camera_status()`` and ``get_camera_capabilities()`` report cached state and
supported features. ``list_recordings()`` lists finalized files under ``output_dir``
and the canonical latest clip. ``download_recording(filename=...)`` accepts a
basename in those locations, excluding symlinks and hidden files. Arbitrary
explicit save destinations are returned as paths and are not exposed for download.

Compatibility commands and AVI files
------------------------------------

Existing ``open``, ``close``, ``start_streaming``, ``stop_streaming``,
``start_recording``, ``stop_recording``, and ``record_video`` commands remain
available. Legacy recording commands now create MP4 files; update explicit
``.avi`` filenames to ``.mp4``. Omitted filenames use timestamped MP4 names under
``output_dir`` and existing files are never overwritten. Legacy
``stop_recording()`` leaves live capture running, while canonical sessions use
``end()`` to close capture. Do not mix the two recording interfaces in one session.

Existing AVI recordings remain listed and downloadable with their original
video MIME type. No files are converted or removed automatically.

For multiple cameras, named instances, and worker-pool sizing, see
:doc:`multiple-cameras`.
