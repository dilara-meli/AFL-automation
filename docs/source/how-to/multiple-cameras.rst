Run one or more cameras on one server
=====================================

``CameraHub`` hosts named camera drivers behind one AFL API server. A hub may
contain a single camera or a mixture of camera implementations. Save one of
the configurations below and launch it with::

   python -m AFL.automation.vision.CameraHub --config cameras.json

Queued operations use AFL's existing ``device`` field::

   client.enqueue(task_name="capture", device="overview")
   client.enqueue(task_name="capture_rgb", device="sample_rgb")

The ``device`` argument may be omitted when the hub contains exactly one
camera. It is required when two or more cameras are configured. Browser routes
select the camera with a query parameter, such as
``/camera_view?device=overview``.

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
