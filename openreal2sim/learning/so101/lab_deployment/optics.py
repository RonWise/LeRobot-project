"""Optional lens correction for SmolVLA RGB inputs. Never modify the recorder's frames."""
from pathlib import Path
import re
import subprocess

import numpy as np

from .core import digest, read

ROLES = {"off": (), "front": ("front",), "wrist": ("wrist",), "both": ("front", "wrist")}


def select_mode(config, model, override=None, *, trial=False):
    # config.json is hashed by the existing test protocol before the first trial.
    modes = config.get("policy_undistort", {})
    if not isinstance(modes, dict) or any(k not in ("S", "R", "SR") or not isinstance(v, str) or v not in ROLES for k, v in modes.items()):
        raise ValueError("Invalid policy_undistort, expected per-model off/front/wrist/both")
    default = modes.get(model, "off")
    mode = default if override is None else override
    if mode not in ROLES:
        raise ValueError("Unknown undistort mode")
    if trial and mode != default:
        raise ValueError("Trial must use the policy_undistort setting in the session config")
    return mode


def make_maps(intrinsics, size):
    import cv2
    from ..lab_toolkit.calibration import AXES, camera

    k, d = camera({"model": "opencv_pinhole", "optical_axes": AXES, **intrinsics})
    w, h = size
    if (intrinsics["size_wh"] != [w, h] or d.ndim != 1 or k[0, 1] or k[1, 0]
            or not (0 <= k[0, 2] < w and 0 <= k[1, 2] < h)):
        raise ValueError("Invalid intrinsics or camera resolution")
    # Keep K, dimensions and principal point as used by the pinhole renderer.
    maps = cv2.initUndistortRectifyMap(k, d, None, k, (w, h), cv2.CV_32FC1)
    if not all(np.isfinite(m).all() for m in maps):
        raise ValueError("Invalid undistortion maps")
    return maps


class LensCorrection:
    def __init__(self, root, cameras, mode, *, verify_all=False):
        root = Path(root)
        manifest = read(root/"configs/robot/BUNDLE_SHA256.json")

        def checked(name):
            path = Path("configs/robot") / name
            if digest(root/path) != manifest.get(str(path)):
                raise ValueError(f"Optics profile hash mismatch for {path}")
            return read(root/path)

        profiles = checked("optics.json")
        self.mode = mode
        self.maps = {}
        self.profiles = {}
        self.metadata = {"mode": mode, "profiles_sha256": manifest["configs/robot/optics.json"],
                         "new_K": "same", "interpolation": "linear", "border": "black", "cameras": {}}
        corrected = ROLES[mode]
        # Capture settings affect raw inputs too, even when no remap is applied.
        for role in ROLES["both"] if verify_all else corrected:
            profile = profiles[role]
            capture = profile["capture"]
            for field, expected in capture.items():
                if cameras[role].get(field) != expected:
                    raise ValueError(f"{role} {field} does not match the calibration profile")
            self.profiles[role] = profile
            if role not in corrected:
                continue
            k = checked(profile["file"])
            self.maps[role] = make_maps(k, (capture["width"], capture["height"]))
            self.metadata["cameras"][role] = dict(profile, intrinsics=k,
                sha256=manifest["configs/robot/"+profile["file"]])

    def check_controls(self):
        """Read back after camera open. Do not write any V4L2 settings."""
        from ..lab_toolkit.qualification_capture import check_focus

        evidence = {}
        for role, profile in self.profiles.items():
            text = subprocess.check_output(
                ["v4l2-ctl", "-d", profile["capture"]["index_or_path"], "--list-ctrls"],
                text=True, timeout=4)
            values = check_focus(role, profile, text)
            match = re.search(r"\bzoom_absolute\b[^\n]*\bvalue=(-?\d+)", text)
            if not match or int(match[1]) != profile["focus"]["evidence"]["zoom_absolute"]:
                actual = match[1] if match else "unavailable"
                expected = profile["focus"]["evidence"]["zoom_absolute"]
                raise ValueError(f"{role} zoom_absolute={actual}, expected {expected}")
            evidence[role] = dict(values, zoom_absolute=int(match[1]))
        return evidence

    def apply(self, frames, *, prefix="", save_raw=None):
        import cv2

        result = frames.copy()
        for role, (mx, my) in self.maps.items():
            key = prefix + role
            rgb = frames[key]
            if rgb.shape != (*mx.shape, 3) or rgb.dtype != np.uint8:
                raise ValueError(f"{role} expected full-resolution uint8 HWC RGB")
            if save_raw is not None:
                np.save(save_raw/f"{role}_raw.npy", rgb, allow_pickle=False)
            result[key] = cv2.remap(rgb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return result
