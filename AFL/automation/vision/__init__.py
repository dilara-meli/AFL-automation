"""Vision drivers and reusable image-processing helpers."""

__all__ = ["CameraHub", "ImageProcessing", "PiCameraDriver", "OT2RidingCam", "RGBCamera", "USBWebcam", "AmcrestNetworkCamera"]


def __getattr__(name):
    """Load drivers on demand so ``python -m`` can execute them cleanly."""
    if name == "CameraHub":
        from .CameraHub import CameraHub

        return CameraHub
    if name == "USBWebcam":
        from .USBWebcam import USBWebcam

        return USBWebcam
    if name == "PiCameraDriver":
        from .PiCameraDriver import PiCameraDriver

        return PiCameraDriver
    if name == "ImageProcessing":
        from .ImageProcessing import ImageProcessing

        return ImageProcessing
    if name == "OT2RidingCam":
        from .OT2RidingCam import OT2RidingCam

        return OT2RidingCam
    if name == "RGBCamera":
        from .RGBCamera import RGBCamera

        return RGBCamera
    if name == "AmcrestNetworkCamera":
        from .AmcrestNetworkCamera import AmcrestNetworkCamera

        globals()[name] = AmcrestNetworkCamera
        return AmcrestNetworkCamera
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
