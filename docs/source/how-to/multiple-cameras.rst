Run one or more cameras on one server
=====================================

``CameraHub`` hosts named camera drivers behind one AFL API server. A hub may
contain a single camera or a mixture of camera implementations. Save one of
the configurations below and launch it with::

   python -m AFL.automation.vision.CameraHub --config cameras.json

Queued operations use AFL's existing ``device`` field::

   client.enqueue(task_name="start", device="overview", record=True)
   # Run the experiment while recording continues in the background.
   client.enqueue(task_name="end", device="overview", save_to_file="experiment.mp4")

The ``device`` argument may be omitted when the hub contains exactly one
camera. It is required when two or more cameras are configured. Browser routes
select the camera with a query parameter, such as
``/camera_view?device=overview``. Call ``start()`` before viewing a USB camera;
read-only browser routes never open hardware.

One USB webcam
--------------

.. code-block:: json

   {
     "_classname": "AFL.automation.vision.CameraHub.CameraHub",
     "cameras": [
       {
         "_classname": "AFL.automation.vision.USBWebcam.USBWebcam",
         "name": "overview",
         "overrides": {"camera_index": 0, "output_dir": "overview_videos"}
       }
     ]
   }

Two USB webcams
---------------

.. code-block:: json

   {
     "_classname": "AFL.automation.vision.CameraHub.CameraHub",
     "cameras": [
       {
         "_classname": "AFL.automation.vision.USBWebcam.USBWebcam",
         "name": "overview",
         "overrides": {"camera_index": 0, "output_dir": "overview_videos"}
       },
       {
         "_classname": "AFL.automation.vision.USBWebcam.USBWebcam",
         "name": "side",
         "overrides": {"camera_index": 1, "output_dir": "side_videos"}
       }
     ]
   }

USB webcam and RGB camera
-------------------------

.. code-block:: json

   {
     "_classname": "AFL.automation.vision.CameraHub.CameraHub",
     "cameras": [
       {
         "_classname": "AFL.automation.vision.USBWebcam.USBWebcam",
         "name": "overview",
         "overrides": {"camera_index": 0, "output_dir": "overview_videos"}
       },
       {
         "_classname": "AFL.automation.vision.RGBCamera.RGBCamera",
         "name": "sample_rgb",
         "overrides": {
           "camera_index": 1,
           "save_path": "sample_rgb_images",
           "background_capture_on_init": false
         }
       }
     ]
   }

Give each camera a distinct output directory. Stored task metadata uses
``CameraHub`` as ``driver_name`` and adds ``camera_name`` and
``camera_driver_class`` for filtering and provenance.

USB webcam and Amcrest camera
-----------------------------

Both drivers use ``start(record=False, use_motion_tracking=False)`` and
``end(save_to_file=None)`` and record video-only MP4 with the MP4V codec.
Configure distinct names so their latest recordings and persistent settings
remain independent:

.. code-block:: json

   {
     "_classname": "AFL.automation.vision.CameraHub.CameraHub",
     "cameras": [
       {
         "_classname": "AFL.automation.vision.USBWebcam.USBWebcam",
         "name": "overview",
         "overrides": {"camera_index": 0, "output_dir": "overview_videos"}
       },
       {
         "_classname": "AFL.automation.vision.AmcrestNetworkCamera.AmcrestNetworkCamera",
         "name": "network",
         "overrides": {
           "host": "camera.example.invalid",
           "username": "CAMERA_USERNAME",
           "password": "CAMERA_PASSWORD"
         }
       }
     ]
   }

Keep camera credentials in private deployment configuration. Hub listings and
task configuration snapshots redact passwords; the child retains its private
connection configuration.

``start(record=True)`` returns after the first usable frame. Call ``end()``
before starting another session, even after a recording cap or disconnection.
``end()`` closes capture and replaces ``<camera-name>_latest.mp4`` under AFL home.
Explicit destinations also replace existing files; relative paths resolve under
AFL home and absolute paths are accepted. A non-recording session leaves existing
clips untouched. Failed saves retain the stopped clip for retry with ``end()``.

``max_recording_seconds`` defaults to 300 for Amcrest and ``null`` (unlimited)
for USB. A configured cap closes capture and finalizes the temporary clip; call
``end()`` to publish it. Amcrest supports ``use_motion_tracking=True`` and restores
the previous camera setting after the session. USB rejects this option.
Amcrest does not provide a browser feed.

Use ``client.enqueue(task_name="end_all")`` to end every camera. The hub attempts
all children even when one fails. ``close_all`` remains a compatibility alias.
Other camera implementations retain their native commands and use ``close()``
as the bulk-shutdown fallback.

Query ``/get_camera_status?device=overview`` and
``/get_camera_capabilities?device=overview`` for cached state and supported
features. Command discovery endpoints accept ``?device=overview`` to describe
that child's exact arguments. The hub quickbar uses ``start`` and ``end``;
legacy ``start_streaming(camera_name=...)`` and
``start_recording(camera_name=..., filename=...)`` remain available for USB.

The hub sizes its Waitress worker pool for the total configured ``max_viewers``
plus two HTTP workers, with a minimum default of eight. Explicit ``server_threads``
or launch-time thread overrides must leave this reserve. A timed USB
``record_video`` compatibility task blocks the shared queue; use separate
``start`` and ``end`` tasks when other camera commands must run concurrently.
