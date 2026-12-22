"""Vision drivers and reusable image-processing helpers."""

__all__ = [
    "ImageProcessing", "PiCameraDriver", "OT2RidingCam", "RGBCamera",
    "USBCamera", "AmcrestNetworkCamera", "ExperimentTelecastDriver", "HawkEyeDriver",
]


def __getattr__(name):
    """Load drivers on demand so ``python -m`` can execute them cleanly."""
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
    if name in ("USBCamera", "AmcrestNetworkCamera"):
        from . import cameras

        globals()[name] = getattr(cameras, name)
        return globals()[name]
    if name == "ExperimentTelecastDriver":
        from .ExperimentTelecastDriver import ExperimentTelecastDriver

        globals()[name] = ExperimentTelecastDriver
        return ExperimentTelecastDriver
    if name == "HawkEyeDriver":
        from .HawkEyeDriver import HawkEyeDriver

        globals()[name] = HawkEyeDriver
        return HawkEyeDriver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
