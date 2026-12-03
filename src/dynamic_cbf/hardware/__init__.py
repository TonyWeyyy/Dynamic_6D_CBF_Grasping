"""Hardware abstraction & brakeless safety layer for B601-RS + Orbbec Gemini 2."""

from .camera import CameraGrabber, MockGemini2Camera, _CameraGrabber, open_camera
from .robot import MockRebotArm, RebotArmAdapter, RobotInterface, RSForceGripperController
from .safety_motion import cradle_zero_fade, generate_cosine_ramp, safe_home_arm

__all__ = [
    "cradle_zero_fade",
    "generate_cosine_ramp",
    "safe_home_arm",
    "RSForceGripperController",
    "RobotInterface",
    "RebotArmAdapter",
    "MockRebotArm",
    "MockGemini2Camera",
    "CameraGrabber",
    "_CameraGrabber",
    "open_camera",
]
