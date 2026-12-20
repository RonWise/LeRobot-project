"""Preview, verify or restore the lab's two saved V4L2 focus settings."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

from openreal2sim.learning.so101.lab_deployment.core import lock_paths
from .vision import read


def settings(session):
    cameras = read(session/"config.json")["cameras"]
    saved = read(session/"camera_reference_day01.json")
    result = {}
    for role in ("front", "wrist"):
        device = Path(cameras[role]["index_or_path"])
        if device.parent != Path("/dev/v4l/by-id"):
            raise ValueError(f"{role}: expected a persistent /dev/v4l/by-id/ device")
        values = saved[role]
        if values.get("focus_automatic_continuous") != "0":
            raise ValueError(f"{role}: invalid manual focus reference")
        result[role] = (device, int(values["focus_absolute"]))
    if result["front"][0] == result["wrist"][0]:
        raise ValueError("Check camera identities")
    return result


def control_names(text, value):
    name = next((name for name in ("focus_automatic_continuous", "focus_auto")
                 if re.search(r"\b"+name+r"\b", text)), None)
    line = next((s for s in text.splitlines() if re.search(r"\bfocus_absolute\b", s)), "")
    fields = {k:int(v) for k,v in re.findall(r"\b(min|max|step)=(-?\d+)", line)}
    if not name or not {"min", "max", "step"} <= fields.keys() or fields["step"] <= 0:
        raise ValueError("Manual V4L2 focus is unavailable")
    if not fields["min"] <= value <= fields["max"] or (value-fields["min"]) % fields["step"]:
        raise ValueError("Saved focus is not supported on this device")
    return {name:0, "focus_absolute":value}


def zoom_control(text, value):
    line = next((s for s in text.splitlines() if re.search(r"\bzoom_absolute\b", s)), "")
    fields = {k:int(v) for k,v in re.findall(r"\b(min|max|step)=(-?\d+)", line)}
    if (not {"min", "max", "step"} <= fields.keys() or fields["step"] <= 0
            or not fields["min"] <= value <= fields["max"]
            or (value-fields["min"]) % fields["step"]):
        raise ValueError(f"Unsupported zoom_absolute={value}")
    return {"zoom_absolute":value}


def v4l(device, command):
    return subprocess.run(["v4l2-ctl", "-d", str(device), command], check=True,
                          text=True, capture_output=True, timeout=5).stdout


def run(args):
    targets = settings(args.session)
    for role, (device, focus) in targets.items():
        print(role, device, "manual", focus)
    if not (args.check or args.apply):
        print("Preview only. No devices opened.")
        return
    from openreal2sim.learning.so101.lab_deployment.optics import LensCorrection
    profiles = LensCorrection(Path(__file__).resolve().parents[2],
                              read(args.session/"config.json")["cameras"], "off", verify_all=True).profiles
    saved = read(args.session/"camera_reference_day01.json")
    for role, profile in profiles.items():
        expected = profile["focus"]["evidence"]
        if any(int(saved[role][k]) != value for k, value in expected.items()):
            raise ValueError(f"{role}: saved controls differ from the calibration profile")
    resolved = [device.resolve(strict=True) for device,_ in targets.values()]
    if len(set(resolved)) != 2 or not all(p.is_char_device() and re.fullmatch(r"/dev/video\d+", str(p))
                                         for p in resolved):
        raise ValueError("Expected distinct V4L2 devices")
    with lock_paths(resolved):
        configure(args, targets)


def configure(args, targets):
    reference = read(args.session/"camera_reference_day01.json")
    plan = {}
    for role, (device, focus) in targets.items():
        if args.apply and subprocess.run(["fuser", "-s", str(device)], timeout=5).returncode != 1:
            raise RuntimeError(f"Close camera users before changing {role}")
        controls = v4l(device, "--list-ctrls")
        plan[role] = control_names(controls, focus)
        plan[role].update(zoom_control(controls, int(reference[role]["zoom_absolute"])))
    for role, (device, _) in targets.items():
        expected = plan[role]
        if args.apply:
            for k,v in expected.items():
                v4l(device, f"--set-ctrl={k}={v}")
        text = v4l(device, "--get-ctrl="+",".join(expected))
        actual = {k:int(v) for k,v in re.findall(r"(\w+):\s*(-?\d+)", text)}
        print(role, actual)
        if expected != actual:
            raise ValueError(f"{role}: focus/zoom mismatch, expected {expected}")
    if args.confirm_geometry:
        cfg = read(args.session/"config.json")
        root = args.confirm_geometry
        robot = cfg["robot"]
        if read(root/"snapshots/follower.json") != read(args.session/robot["calibration_dir"]/(robot["id"]+".json")):
            raise ValueError("Geometry session calibration mismatch")
        command = [sys.executable, "-B", "tools/so101_lab/qualification_session.py", "configure",
                   "--session", str(root), "--follower-port", robot["port"], "--confirm-identities-and-fixed-focus"]
        for role, (device, _) in targets.items():
            cam = cfg["cameras"][role]
            flag = "--"+role
            command += [flag, str(device), flag+"-identity", device.name, flag+"-focus", json.dumps(plan[role]),
                        flag+"-size", str(cam["width"]), str(cam["height"]), flag+"-fps", str(cam["fps"]),
                        flag+"-fourcc", cam["fourcc"]]
        subprocess.run(command, check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--apply", action="store_true")
    p.add_argument("--confirm-geometry", type=Path, help="Confirm identities and configure unstarted session")
    args = p.parse_args()
    if args.confirm_geometry and not args.check:
        p.error("--confirm-geometry requires --check after verifying identities")
    run(args)
