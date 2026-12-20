#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Interactive SO101 replay and live SmolVLA inference viewer.

This script replays a recorded `rl4vla_raw_episode*.npz` action sequence inside
the OpenReal2Sim ManiSkill viewer using either explicit CLI inputs or a
same-name replay-config from a config bundle.

Live SmolVLA uses --policy_socket instead of a recorded trajectory, with the
same GUI and --config_path/--key. --action_chunk_mode fixed|rtc selects the
executor; --action_steps sets K. See README.md.

SO101 input uses state_rad (T+1, 6), action_rad (T, 6), timestamp_s (T+1).
--replay_mode action applies recorded commands, state uses next measured joint
positions as PD targets, and kinematic sets measured joints without physics.
All start at state_rad[0]; no additional calibration offsets are applied.

"""

from __future__ import annotations

import argparse
import copy
import csv
import io
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

os.environ.setdefault("DISPLAY", ":0")
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
os.environ["__GLX_VENDOR_LIBRARY_NAME"] = os.environ.get("__GLX_VENDOR_LIBRARY_NAME", "nvidia")
os.environ["__NV_PRIME_RENDER_OFFLOAD"] = os.environ.get("__NV_PRIME_RENDER_OFFLOAD", "1")
os.environ["__VK_LAYER_NV_optimus"] = os.environ.get("__VK_LAYER_NV_optimus", "NVIDIA_only")

_NVIDIA_LIB_PATHS = ["/usr/local/nvidia/lib", "/usr/local/nvidia/lib64"]
_PHYSX_LIB_DIR = "/root/.sapien/physx/105.1-physx-5.3.1.patch0"
_current_ld_path = os.environ.get("LD_LIBRARY_PATH", "")
for _nvidia_path in _NVIDIA_LIB_PATHS:
    if os.path.exists(_nvidia_path) and _nvidia_path not in _current_ld_path:
        _current_ld_path = f"{_nvidia_path}:{_current_ld_path}" if _current_ld_path else _nvidia_path
if os.path.exists(_PHYSX_LIB_DIR) and _PHYSX_LIB_DIR not in _current_ld_path:
    _current_ld_path = f"{_PHYSX_LIB_DIR}:{_current_ld_path}" if _current_ld_path else _PHYSX_LIB_DIR
if _current_ld_path != os.environ.get("LD_LIBRARY_PATH", ""):
    os.environ["LD_LIBRARY_PATH"] = _current_ld_path

import gymnasium as gym
import imageio
import numpy as np
import yaml
from sapien.utils.viewer.plugin import Plugin


REPO_ROOT = Path(__file__).resolve().parents[4]
MANISKILL_ROOT = REPO_ROOT / "openreal2sim" / "simulation" / "maniskill"
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
if str(MANISKILL_ROOT) not in sys.path:
    sys.path.append(str(MANISKILL_ROOT))

from openreal2sim.simulation.maniskill import agents  # noqa: F401 - registers agents
from openreal2sim.simulation.maniskill import envs  # noqa: F401 - registers OpenReal2Sim-v0
from openreal2sim.simulation.maniskill.utils.viewer_function_keys import FocusedFunctionKeys


DEFAULT_CONTROL_MODE = "arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos"
EE_DELTA_CONTROL_MODES = {
    "pd_ee_delta_pose",
    "pd_ee_delta_pos",
    "pd_ee_target_delta_pose",
    DEFAULT_CONTROL_MODE,
}
DEFAULT_VIDEO_FPS = 30
DEFAULT_VIDEO_FORMAT = "mp4"
DEFAULT_VIDEO_CODEC = "auto"
DEFAULT_GIF_FPS = 15
DEFAULT_GIF_SCALE_WIDTH = 800
REQUIRED_HAND_POSE_BINDINGS = (
    "open",
    "close",
    "full_open",
    "pinch",
    "tripod",
    "thumb_abduction_full",
    "thumb_abduction_partial",
)
YELLOW = "\033[33m"
RESET = "\033[0m"


@dataclass
class ReplayContext:
    npz_path: Path
    payload: dict[str, Any]
    runtime_config_path: Path | None
    runtime_config: dict[str, Any] | None
    runtime_request: dict[str, Any] | None
    scene_path: Path
    key: str
    task_object_id: str
    task_type: str
    instruction: str
    object_placements: dict[str, Any] | None
    embedded_runtime_bundle_used: bool = False


def _warn(message: str) -> None:
    print(f"{YELLOW}[WARNING] {message}{RESET}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SO101 NPZ or LeRobot replay, or live SmolVLA via --policy_socket."
    )
    parser.add_argument("--npz_path", help="Path to rl4vla_raw_episode*.npz")
    parser.add_argument("--scene", default=None, help="scene.json path for the replay environment.")
    parser.add_argument(
        "--config_path",
        default=None,
        help=(
            "Runtime/base config YAML used to construct the env, or a directory "
            "containing one replay-config YAML per npz basename. Optional when "
            "the rl4vla_raw_episode npz carries an embedded runtime bundle."
        ),
    )
    parser.add_argument("--key", default=None, help="Config key inside config_path.")
    parser.add_argument("--sr-batch", metavar="N/TOTAL", help="SR batch number for progress messages")
    parser.add_argument("--task_object_id", default=None, help="Manipulation target object id.")
    parser.add_argument(
        "--task_type",
        default=None,
        help="Task type for replay metadata. Defaults to embedded/runtime replay metadata or 'pick_up'.",
    )
    parser.add_argument(
        "--instruction",
        default=None,
        help="Optional instruction override. Defaults to instruction stored in the npz payload.",
    )
    parser.add_argument(
        "--object_placements_json_path",
        default=None,
        help="Manual fallback JSON/YAML with object_placements override when no runtime_request is available.",
    )
    parser.add_argument(
        "--control_mode",
        default=None,
        help="Override control mode. Defaults to runtime config local.simulation.control_mode.",
    )
    parser.add_argument("--render_backend", default="gpu", help="Viewer render backend.")
    parser.add_argument("--sim_backend", default="physx_cuda", help="Simulation backend.")
    parser.add_argument("--window_width", type=int, default=1920, help="Viewer window width.")
    parser.add_argument("--window_height", type=int, default=1080, help="Viewer window height.")
    parser.add_argument("--playback_fps", type=float, default=20.0, help="Autoplay target FPS.")
    parser.add_argument("--output_dir", default=None, help="Directory for replay video artifacts.")
    parser.add_argument("--video_basename", default=None, help="Output basename without extension.")
    parser.add_argument("--video_format", default=None, help="Override saved video format (e.g. mkv, mp4).")
    parser.add_argument("--video_codec", default=None, help="Override video codec: auto uses H.264/NVENC (SO101_VIDEO_ENCODER=cpu opts into CPU); ffv1 requires MKV.")
    parser.add_argument("--video_fps", type=int, default=None, help="Override saved video FPS.")
    parser.add_argument("--enable_video_capture", action="store_true",
                        help="Opt in to streamed manual V video/GIF capture (default: disabled; no manual buffers).")
    parser.add_argument("--save_viewer_video", action=argparse.BooleanOptionalAction, default=True,
                        help="With --enable_video_capture, also record the interactive window view (default: enabled).")
    parser.add_argument("--gif_fps", type=int, default=DEFAULT_GIF_FPS, help="GIF FPS for the sidecar.")
    parser.add_argument(
        "--gif_scale_width",
        type=int,
        default=DEFAULT_GIF_SCALE_WIDTH,
        help="GIF width in pixels for ffmpeg scaling.",
    )
    parser.add_argument(
        "--save_video",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="With --enable_video_capture, save video via V (default: enabled).",
    )
    parser.add_argument(
        "--save_gif",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="With --enable_video_capture, create a GIF on V (default: enabled).",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Resolve replay context and print it without opening the viewer.",
    )
    parser.add_argument(
        "--extract_embedded_bundle",
        action="store_true",
        help=(
            "Extract embedded runtime_config.yaml and runtime_request.json from the npz "
            "into a sibling directory named after the npz stem. Works in both replay and dry-run modes."
        ),
    )
    parser.add_argument("--replay_mode", choices=["action", "state", "kinematic"], default="action",
                        help="SO101 recording: recorded commands, measured-state PD targets, or exact poses without physics.")
    parser.add_argument("--clip_initial_to_urdf", action=argparse.BooleanOptionalAction, default=True,
                        help="Clip an out-of-limits action/state initial pose to existing URDF limits (default: enabled); source states and limits stay unchanged. Disable for strict validation.")
    parser.add_argument("--show_axes", action=argparse.BooleanOptionalAction, default=False,
                        help="Show X/Y/Z direction arrows in the scene (default: disabled); F8 toggles them. Sensor recordings are unaffected; window video includes visible axes.")
    parser.add_argument("--axes_frame", choices=["world_at_base", "base", "world", "both"], default="world_at_base",
                        help="Default: world directions anchored at the base, matching object_placements XY. F7 cycles frames.")
    parser.add_argument("--axes_scale", type=float, default=.2, help="Scene axes scale in metres (default: 0.2).")
    parser.add_argument("--autoplay", action="store_true", help="Start playing when the viewer opens.")
    parser.add_argument("--exit_after_replay", action="store_true", help="Exit when playback completes (use with --autoplay).")
    parser.add_argument("--save_on_exit", action="store_true", help="Save the buffered video/GIF on normal exit.")
    from openreal2sim.learning.so101.dataset_io.client import add_arguments
    add_arguments(parser)
    from openreal2sim.learning.so101.live_policy import add_live_arguments, validate_live_arguments
    add_live_arguments(parser)
    args = parser.parse_args()
    if args.save_on_exit and not args.enable_video_capture:
        parser.error("--save_on_exit requires --enable_video_capture")
    if not np.isfinite(args.axes_scale) or args.axes_scale <= 0:
        parser.error("--axes_scale must be finite and positive")
    if sum(bool(value) for value in (args.npz_path, args.lerobot_root, args.policy_socket)) != 1:
        parser.error("Provide exactly one of --npz_path, --lerobot_root and --policy_socket")
    try:
        validate_live_arguments(args)
    except ValueError as error:
        parser.error(str(error))
    if args.headless and not args.policy_socket:
        parser.error("--headless is available for live policy mode; replay uses the interactive viewer")
    return args


def _repo_relative_or_self(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except Exception:
        return str(path)


def _normalize_path(raw_path: str | os.PathLike[str] | None, *, base_dirs: Iterable[Path] = ()) -> Path | None:
    if raw_path is None:
        return None
    raw = str(raw_path).strip()
    if not raw:
        return None

    candidates: list[Path] = []
    path_obj = Path(raw).expanduser()
    if path_obj.is_absolute():
        candidates.append(path_obj)
        if raw.startswith("/app/"):
            candidates.append(REPO_ROOT / Path(raw).relative_to("/app"))
    else:
        for base_dir in base_dirs:
            candidates.append((base_dir / path_obj).resolve())
        candidates.append((REPO_ROOT / path_obj).resolve())

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    return candidates[0].resolve() if candidates else path_obj.resolve()


def _deep_merge(base: Any, override: Any) -> Any:
    if isinstance(base, dict) and isinstance(override, dict):
        merged = copy.deepcopy(base)
        for key, value in override.items():
            if key in merged:
                merged[key] = _deep_merge(merged[key], value)
            else:
                merged[key] = copy.deepcopy(value)
        return merged
    return copy.deepcopy(override)


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"Expected a mapping in YAML file: {path}")
    return payload


def _load_yaml_text(text: str, *, label: str) -> dict[str, Any]:
    payload = yaml.safe_load(text)
    if not isinstance(payload, dict):
        raise RuntimeError(f"Expected a mapping in embedded YAML payload: {label}")
    return payload


def _load_json_or_yaml(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    return yaml.safe_load(text)


def _load_embedded_runtime_request_payload(payload: Mapping[str, Any], *, npz_path: Path) -> dict[str, Any] | None:
    raw = payload.get("embedded_runtime_request_json")
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise RuntimeError(
            f"Embedded runtime request payload in {npz_path} must be a non-empty JSON string."
        )
    decoded = json.loads(raw)
    if not isinstance(decoded, dict):
        raise RuntimeError(
            f"Embedded runtime request payload in {npz_path} must decode to a JSON mapping."
        )
    return decoded


def _load_embedded_runtime_config_payload(payload: Mapping[str, Any], *, npz_path: Path) -> dict[str, Any] | None:
    raw = payload.get("embedded_runtime_config_yaml")
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise RuntimeError(
            f"Embedded runtime config payload in {npz_path} must be a non-empty YAML string."
        )
    return _load_yaml_text(raw, label=str(npz_path))


def _infer_runtime_config_key(
    runtime_config: Mapping[str, Any],
    *,
    embedded_runtime_request: Mapping[str, Any] | None = None,
) -> str:
    if embedded_runtime_request is not None:
        embedded_key = str(embedded_runtime_request.get("key") or "").strip()
        if embedded_key:
            return embedded_key
    keys_value = runtime_config.get("keys")
    if isinstance(keys_value, list):
        normalized_keys = [str(item).strip() for item in keys_value if str(item).strip()]
        if len(normalized_keys) == 1:
            return normalized_keys[0]
    local_cfg = runtime_config.get("local")
    if isinstance(local_cfg, dict):
        local_keys = [str(item).strip() for item in local_cfg.keys() if str(item).strip()]
        if len(local_keys) == 1:
            return local_keys[0]
    raise RuntimeError(
        "Replay key is missing. Pass --key explicitly, use replay_viewer.key, or provide "
        "an embedded/runtime config with exactly one key."
    )


def _resolve_runtime_config_path(config_path_arg: str, npz_path: Path) -> Path:
    config_candidate = _normalize_path(config_path_arg, base_dirs=[Path.cwd(), REPO_ROOT, npz_path.parent])
    if config_candidate is None or not config_candidate.exists():
        raise FileNotFoundError(f"--config_path not found: {config_path_arg}")

    if config_candidate.is_file():
        return config_candidate

    index_path = config_candidate / "replay_index.tsv"
    if index_path.exists():
        npz_relpath_candidates: list[str] = []
        try:
            npz_relpath_candidates.append(str(npz_path.resolve().relative_to(REPO_ROOT / "runs" / "dataset")))
        except Exception:
            pass
        npz_parts = npz_path.parts
        if "runs" in npz_parts and "dataset" in npz_parts:
            try:
                runs_index = npz_parts.index("runs")
                if npz_parts[runs_index + 1] == "dataset":
                    npz_relpath_candidates.append(str(Path(*npz_parts[runs_index + 2 :])))
            except Exception:
                pass
        if "/app/runs/dataset/" in npz_path.as_posix():
            npz_relpath_candidates.append(npz_path.as_posix().split("/app/runs/dataset/", 1)[1])

        with index_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                relpath = str(row.get("npz_relpath") or "").strip()
                if relpath and relpath in npz_relpath_candidates:
                    config_filename = str(row.get("config_filename") or "").strip()
                    if config_filename:
                        candidate = config_candidate / config_filename
                        if candidate.exists():
                            return candidate.resolve()

    config_names = [
        f"{npz_path.name}.yaml",
        f"{npz_path.name}.yml",
        f"{npz_path.stem}.yaml",
        f"{npz_path.stem}.yml",
    ]
    for config_name in config_names:
        candidate = config_candidate / config_name
        if candidate.exists():
            return candidate.resolve()

    raise FileNotFoundError(
        "Could not find a same-name replay config inside bundle dir "
        f"{config_candidate} for npz {npz_path.name}"
    )


def _load_profile(config_path: Path | None, profile_name: str | None) -> dict[str, Any] | None:
    if config_path is None or profile_name is None:
        return None
    payload = _load_yaml(config_path)
    profiles = payload.get("profiles")
    if not isinstance(profiles, dict):
        raise RuntimeError(f"Profile config does not contain a 'profiles' mapping: {config_path}")
    profile = profiles.get(profile_name)
    if not isinstance(profile, dict):
        raise RuntimeError(
            f"Profile '{profile_name}' was not found in {config_path}"
        )
    return copy.deepcopy(profile)


def _load_named_profile(
    config_path: Path | None,
    profile_name: str | None,
    *,
    scope: str,
    summary_fields: tuple[str, ...] = (),
) -> dict[str, Any] | None:
    profile = _load_profile(config_path, profile_name)
    if profile is None:
        return None
    summary = ", ".join(f"{field}={profile[field]}" for field in summary_fields if field in profile)
    if summary:
        print(f"[{scope}] Loaded profile '{profile_name}' from {config_path}: {summary}")
    else:
        print(f"[{scope}] Loaded profile '{profile_name}' from {config_path}")
    return profile


def _build_hand_qpos_from_pose(
    agent: Any,
    pose_cfg_path: Path,
    pose_name: str,
    pose_data: Mapping[str, Any],
) -> np.ndarray:
    joints = pose_data.get("joints")
    if not isinstance(joints, dict):
        raise ValueError(f"Hand pose '{pose_name}' in {pose_cfg_path} must define a 'joints' mapping")
    hand_names = list(getattr(agent, "hand_joint_names", []))
    missing = [name for name in hand_names if name not in joints]
    extra = [name for name in joints.keys() if name not in hand_names]
    if missing or extra:
        raise RuntimeError(
            f"Hand pose '{pose_name}' joint-name mismatch in {pose_cfg_path}\n"
            f"expected_hand_joint_names={hand_names}\n"
            f"missing={missing}\n"
            f"extra={extra}"
        )
    return np.asarray([float(joints[name]) for name in hand_names], dtype=np.float32)


def _apply_hand_pose_config_to_agent(
    agent: Any,
    hand_pose_config: Path | None,
    *,
    open_preset_name: str | None = None,
    close_preset_name: str | None = None,
    required_bindings: Sequence[str] = REQUIRED_HAND_POSE_BINDINGS,
) -> bool:
    if hand_pose_config is None:
        return False
    hand_names = list(getattr(agent, "hand_joint_names", []))
    if not hand_names:
        _warn(
            f"Agent uid='{getattr(agent, 'uid', 'unknown')}' does not expose hand_joint_names; "
            f"cannot apply hand pose config '{hand_pose_config}'."
        )
        return False
    cfg = _load_yaml(hand_pose_config)
    poses = cfg.get("poses")
    bindings = cfg.get("bindings", {})
    if not isinstance(poses, dict):
        raise ValueError(f"Hand pose config must define a 'poses' mapping: {hand_pose_config}")
    if not isinstance(bindings, dict):
        raise ValueError(f"Hand pose config bindings must be a mapping: {hand_pose_config}")
    missing_bindings = [name for name in required_bindings if name not in bindings]
    if missing_bindings:
        raise KeyError(f"Hand pose config {hand_pose_config} is missing required bindings: {missing_bindings}")
    resolved_open = open_preset_name or bindings.get("open")
    resolved_close = close_preset_name or bindings.get("close")
    if resolved_open not in poses or resolved_close not in poses:
        raise KeyError(
            f"Hand pose config {hand_pose_config} is missing open/close presets referenced by bindings: "
            f"open={resolved_open}, close={resolved_close}"
        )
    all_qpos_presets = {
        pose_name: _build_hand_qpos_from_pose(agent, hand_pose_config, pose_name, pose_data)
        for pose_name, pose_data in poses.items()
    }
    agent._debug_hand_pose_config_path = str(hand_pose_config)
    agent._debug_hand_pose_bindings = dict(bindings)
    agent._debug_hand_pose_presets = all_qpos_presets
    agent.hand_open_qpos = all_qpos_presets[str(resolved_open)].copy()
    agent.hand_close_qpos = all_qpos_presets[str(resolved_close)].copy()
    controller = getattr(agent, "controller", None)
    gripper_controller = getattr(controller, "controllers", {}).get("gripper") if controller is not None else None
    if gripper_controller is not None and hasattr(gripper_controller, "config"):
        if hasattr(gripper_controller.config, "open_qpos"):
            gripper_controller.config.open_qpos = agent.hand_open_qpos.tolist()
        if hasattr(gripper_controller.config, "close_qpos"):
            gripper_controller.config.close_qpos = agent.hand_close_qpos.tolist()
        print("[HandPose] Updated runtime gripper controller open/close presets.")
    print(
        f"[HandPose] Loaded hand pose presets from {hand_pose_config}: "
        f"open='{resolved_open}', close='{resolved_close}'"
    )
    print(f"[HandPose] bindings={bindings}")
    print(
        f"[HandPose] hand_open_qpos={np.array2string(agent.hand_open_qpos, precision=4, suppress_small=True, max_line_width=200)}"
    )
    print(
        f"[HandPose] hand_close_qpos={np.array2string(agent.hand_close_qpos, precision=4, suppress_small=True, max_line_width=200)}"
    )
    return True


def _sync_controller_targets_to_current_state(env_unwrapped: Any) -> None:
    sync_fn = getattr(env_unwrapped, "_sync_agent_controller_targets_to_current_state", None)
    if callable(sync_fn):
        sync_fn()
        return
    controller = getattr(getattr(env_unwrapped, "agent", None), "controller", None)
    if controller is None:
        return

    def _sync_one(ctrl: Any) -> None:
        subcontrollers = getattr(ctrl, "controllers", None)
        if isinstance(subcontrollers, dict):
            for sub in subcontrollers.values():
                _sync_one(sub)
            return
        try:
            ctrl.reset()
        except Exception:
            return
        if not hasattr(ctrl, "set_drive_targets") or not hasattr(ctrl, "qpos"):
            return
        try:
            targets = ctrl.qpos
            if hasattr(targets, "clone"):
                targets = targets.clone()
            if hasattr(targets, "ndim") and int(targets.ndim) == 1:
                targets = targets.unsqueeze(0)
            ctrl.set_drive_targets(targets)
        except Exception:
            return

    _sync_one(controller)


def _is_ee_delta_control_mode(control_mode: str | None) -> bool:
    return str(control_mode or "").strip() in EE_DELTA_CONTROL_MODES


def _select_startup_stabilize_control_mode(
    *,
    supported_control_modes: Sequence[str],
    requested_control_mode: str | None,
) -> str | None:
    if not _is_ee_delta_control_mode(requested_control_mode):
        return requested_control_mode
    supported = list(supported_control_modes or [])
    if "pd_joint_pos" in supported:
        return "pd_joint_pos"
    if "pd_joint_pos_vel" in supported:
        return "pd_joint_pos_vel"
    return None


def _map_teleop_gripper_signal_to_controller(signal_value: Any, target_state: str) -> float:
    magnitude = abs(float(signal_value))
    if target_state == "open":
        return magnitude
    if target_state == "close":
        return -magnitude
    raise ValueError(f"Unsupported gripper target_state: {target_state}")


def _get_robot_qpos(env: Any) -> np.ndarray:
    qpos = env.unwrapped.agent.robot.get_qpos()
    if hasattr(qpos, "detach") and callable(getattr(qpos, "detach", None)):
        qpos = qpos.detach().cpu().numpy()
    elif hasattr(qpos, "cpu") and callable(getattr(qpos, "cpu", None)):
        qpos = qpos.cpu().numpy()
    qpos = np.asarray(qpos, dtype=np.float32)
    if qpos.ndim > 1:
        qpos = qpos[0]
    return qpos.reshape(-1)


def _get_robot_joint_names(env: Any) -> list[str]:
    joints = env.unwrapped.agent.robot.get_active_joints()
    names: list[str] = []
    for joint in joints:
        name = getattr(joint, "name", None)
        names.append(str(name) if name is not None else "<unnamed>")
    return names


def _log_manual_step_state(env: Any, *, action: np.ndarray, step_index_before: int, step_count: int) -> None:
    qpos = _get_robot_qpos(env)
    joint_names = _get_robot_joint_names(env)
    print(
        "[ReplayStep] step={}/{} action={}".format(
            int(step_index_before + 1),
            int(step_count),
            np.array2string(np.asarray(action, dtype=np.float32).reshape(-1), precision=4, suppress_small=True, max_line_width=200),
        )
    )
    print(f"[ReplayStep] qpos_joint_order={joint_names}")
    print(
        "[ReplayStep] qpos={}".format(
            np.array2string(qpos, precision=4, suppress_small=True, max_line_width=200)
        )
    )


def _build_hold_action(env: Any, control_mode: str | None, gripper_hold_signal: float | None = None) -> np.ndarray:
    action_space = getattr(env, "action_space", None)
    shape = getattr(action_space, "shape", None)
    action_dim = int(shape[-1]) if shape is not None and len(shape) > 0 else 0
    if _is_ee_delta_control_mode(control_mode):
        if action_dim <= 0:
            action_dim = 7
        action = np.zeros(action_dim, dtype=np.float32)
        if (action_dim == 4 or action_dim >= 7) and gripper_hold_signal is not None:
            action[3 if action_dim == 4 else 6] = _map_teleop_gripper_signal_to_controller(gripper_hold_signal, "open")
        return action
    robot_qpos = _get_robot_qpos(env)
    if robot_qpos.size <= 0:
        raise RuntimeError("Viewer replay could not determine robot qpos for startup stabilization.")
    return robot_qpos.astype(np.float32, copy=True)


def _stabilize_env(
    env: Any,
    settle_steps: int,
    control_mode: str | None,
    gripper_hold_signal: float | None = None,
) -> None:
    settle_steps = int(settle_steps or 0)
    if settle_steps <= 0:
        return
    print(f"[Init] Stabilizing scene with {settle_steps} hold steps...")
    for _ in range(settle_steps):
        hold_action = _build_hold_action(env, control_mode, gripper_hold_signal=gripper_hold_signal)
        if hold_action.ndim == 1:
            hold_action = hold_action.reshape(1, -1)
        env.step(hold_action)


@contextmanager
def _temporary_agent_control_mode(env: Any, target_control_mode: str | None, reason: str):
    env_unwrapped = env.unwrapped
    agent = getattr(env_unwrapped, "agent", None)
    if agent is None or target_control_mode is None:
        yield None
        return
    previous_control_mode = getattr(agent, "control_mode", None)
    if previous_control_mode == target_control_mode:
        print(
            f"[PlannerDebug] control_mode already '{target_control_mode}' for {reason}; "
            "reusing active controller."
        )
        yield previous_control_mode
        return
    print(
        f"[PlannerDebug] Switching control_mode for {reason}: "
        f"'{previous_control_mode}' -> '{target_control_mode}'"
    )
    agent.set_control_mode(target_control_mode)
    try:
        yield previous_control_mode
    finally:
        if previous_control_mode is not None and getattr(agent, "control_mode", None) != previous_control_mode:
            print(
                f"[PlannerDebug] Restoring control_mode after {reason}: "
                f"'{getattr(agent, 'control_mode', None)}' -> '{previous_control_mode}'"
            )
            agent.set_control_mode(previous_control_mode)


def _log_hand_joint_state(env_unwrapped: Any, *, label: str) -> None:
    agent = getattr(env_unwrapped, "agent", None)
    if agent is None:
        return
    hand_joint_names = list(getattr(agent, "hand_joint_names", []) or [])
    if not hand_joint_names:
        print(f"[HandPresetDebug] label={label} hand_joint_names unavailable")
        return
    robot_qpos = _get_robot_qpos(type("EnvProxy", (), {"unwrapped": env_unwrapped})())
    arm_dof = len(getattr(agent, "arm_joint_names", []) or [])
    hand_dof = len(hand_joint_names)
    robot_hand_qpos = robot_qpos[arm_dof:arm_dof + hand_dof]
    print(f"[HandPresetDebug] label={label} hand_joint_names={hand_joint_names}")
    print(
        "[HandPresetDebug] label={} robot_hand_qpos={}".format(
            label,
            np.array2string(robot_hand_qpos, precision=4, suppress_small=True, max_line_width=200),
        )
    )
    if hasattr(agent, "hand_open_qpos"):
        print(
            "[HandPresetDebug] label={} hand_open_qpos={}".format(
                label,
                np.array2string(np.asarray(agent.hand_open_qpos, dtype=np.float32).reshape(-1), precision=4, suppress_small=True, max_line_width=200),
            )
        )
    if hasattr(agent, "hand_close_qpos"):
        print(
            "[HandPresetDebug] label={} hand_close_qpos={}".format(
                label,
                np.array2string(np.asarray(agent.hand_close_qpos, dtype=np.float32).reshape(-1), precision=4, suppress_small=True, max_line_width=200),
            )
        )
    gripper_controller = getattr(getattr(agent, "controller", None), "controllers", {}).get("gripper")
    config = getattr(gripper_controller, "config", None) if gripper_controller is not None else None
    if config is not None and hasattr(config, "open_qpos"):
        print(
            "[HandPresetDebug] label={} controller_open_qpos={}".format(
                label,
                np.array2string(np.asarray(config.open_qpos, dtype=np.float32).reshape(-1), precision=4, suppress_small=True, max_line_width=200),
            )
        )
    if config is not None and hasattr(config, "close_qpos"):
        print(
            "[HandPresetDebug] label={} controller_close_qpos={}".format(
                label,
                np.array2string(np.asarray(config.close_qpos, dtype=np.float32).reshape(-1), precision=4, suppress_small=True, max_line_width=200),
            )
        )


def _load_npz_payload(npz_path: Path) -> dict[str, Any]:
    with np.load(npz_path, allow_pickle=False) as archive:
        payload = {key: archive[key] for key in archive.files}
    for key in ("embedded_runtime_config_yaml", "embedded_runtime_request_json"):
        value = payload.get(key)
        if isinstance(value, np.ndarray) and value.ndim == 0 and value.dtype.kind in "US":
            value = value.item()
            payload[key] = value.decode("utf-8") if isinstance(value, bytes) else value
    if "commanded_action" in payload and "measured_state" in payload and "state_rad" not in payload:
        count = len(payload["commanded_action"])
        terminal = payload.get("terminal_measured_state")
        if count == 0 or terminal is None:
            raise ValueError("Raw planner replay requires nonempty actions and terminal state")
        payload["state_rad"] = np.concatenate([payload["measured_state"], np.asarray(terminal)[None]])
        payload["action_rad"] = payload["commanded_action"]
    return payload


def _load_replay_context(args: argparse.Namespace) -> ReplayContext:
    npz_path = _normalize_path(args.npz_path, base_dirs=[Path.cwd(), REPO_ROOT])
    if npz_path is None or not npz_path.exists():
        raise FileNotFoundError(f"Replay npz not found: {args.npz_path}")

    payload = _load_npz_payload(npz_path)
    if bool(payload.get('requires_continuation_state',False)) and args.replay_mode!='kinematic':
        raise ValueError('DAgger continuation is not a resettable physical episode; inspect recorded videos or use --replay_mode kinematic for joint visualization only')
    embedded_runtime_request = _load_embedded_runtime_request_payload(payload, npz_path=npz_path)
    embedded_runtime_config = _load_embedded_runtime_config_payload(payload, npz_path=npz_path)
    embedded_runtime_bundle_used = False
    runtime_config_path: Path | None
    runtime_config: dict[str, Any] | None
    if args.config_path:
        runtime_config_path = _resolve_runtime_config_path(args.config_path, npz_path)
        runtime_config = _load_yaml(runtime_config_path)
    elif embedded_runtime_config is not None:
        runtime_config = copy.deepcopy(embedded_runtime_config)
        runtime_config_path = _normalize_path(
            None if embedded_runtime_request is None else embedded_runtime_request.get("runtime_config_path"),
            base_dirs=[npz_path.parent, REPO_ROOT, Path.cwd()],
        )
        embedded_runtime_bundle_used = True
    else:
        raise FileNotFoundError(
            "Replay runtime config is missing. Pass --config_path explicitly or use "
            "an rl4vla_raw_episode npz with embedded_runtime_config_yaml."
        )
    replay_viewer_cfg = runtime_config.get("replay_viewer", {})
    if not isinstance(replay_viewer_cfg, dict):
        replay_viewer_cfg = {}

    scene_value = args.scene or replay_viewer_cfg.get("scene_path")
    if scene_value is None and embedded_runtime_request is not None:
        scene_value = embedded_runtime_request.get("scene_path")
    scene_path = _normalize_path(scene_value, base_dirs=[Path.cwd(), REPO_ROOT, npz_path.parent])
    if scene_path is None:
        scene_key = args.key or replay_viewer_cfg.get("key") or _infer_runtime_config_key(
            runtime_config, embedded_runtime_request=embedded_runtime_request)
        scene_value = runtime_config.get("local", {}).get(scene_key, {}).get("simulation", {}).get("scene_json_path")
        scene_path = _normalize_path(scene_value, base_dirs=[REPO_ROOT, Path.cwd()])
    if scene_path is None:
        raise FileNotFoundError(
            "Replay scene path is missing. Pass --scene explicitly or use a replay-config "
            "that contains replay_viewer.scene_path, or use an embedded runtime request bundle."
        )

    key = str(
        args.key
        or replay_viewer_cfg.get("key")
        or _infer_runtime_config_key(runtime_config, embedded_runtime_request=embedded_runtime_request)
    ).strip()
    if not key:
        raise RuntimeError("Replay key resolution produced an empty string.")

    global_sim = (
        runtime_config.get("global", {}).get("simulation", {})
        if isinstance(runtime_config.get("global"), dict)
        else {}
    )
    local_sim = (
        runtime_config.get("local", {}).get(key, {}).get("simulation", {})
        if isinstance(runtime_config.get("local"), dict)
        else {}
    )
    if not isinstance(global_sim, dict):
        global_sim = {}
    if not isinstance(local_sim, dict):
        local_sim = {}
    merged_sim = _deep_merge(global_sim, local_sim)

    task_object_id = str(
        args.task_object_id
        or replay_viewer_cfg.get("task_object_id")
        or (None if embedded_runtime_request is None else embedded_runtime_request.get("task_object_id"))
        or merged_sim.get("manip_object_id")
        or ""
    ).strip()
    if not task_object_id:
        raise RuntimeError(
            "Replay task_object_id is missing. Pass --task_object_id explicitly or use "
            "a replay-config that contains replay_viewer.task_object_id, or use an embedded runtime bundle."
        )

    task_type = str(
        args.task_type
        or replay_viewer_cfg.get("task_type")
        or (None if embedded_runtime_request is None else embedded_runtime_request.get("task_type"))
        or "pick_up"
    )
    instruction = str(
        args.instruction
        or replay_viewer_cfg.get("instruction")
        or (None if embedded_runtime_request is None else embedded_runtime_request.get("dense_episode_instruction"))
        or payload.get("instruction")
        or f"Pick up {task_object_id}."
    )
    object_placements = None
    if args.object_placements_json_path:
        placements_path = _normalize_path(
            args.object_placements_json_path,
            base_dirs=[Path.cwd(), REPO_ROOT, npz_path.parent],
        )
        if placements_path is None or not placements_path.exists():
            raise FileNotFoundError(f"--object_placements_json_path not found: {args.object_placements_json_path}")
        object_placements = _load_json_or_yaml(placements_path)

    if not scene_path.exists():
        raise FileNotFoundError(f"Resolved scene_path does not exist: {scene_path}")

    return ReplayContext(
        npz_path=npz_path,
        payload=payload,
        runtime_config_path=runtime_config_path,
        runtime_config=runtime_config,
        runtime_request=(None if embedded_runtime_request is None else copy.deepcopy(embedded_runtime_request)),
        scene_path=scene_path,
        key=str(key),
        task_object_id=str(task_object_id),
        task_type=str(task_type or "pick_up"),
        instruction=str(instruction or f"Pick up {task_object_id}."),
        object_placements=copy.deepcopy(object_placements) if isinstance(object_placements, dict) else object_placements,
        embedded_runtime_bundle_used=bool(embedded_runtime_bundle_used),
    )


def _load_policy_context(args: argparse.Namespace) -> ReplayContext:
    """Use the same scene/config contract, with a policy instead of an input NPZ."""
    import uuid

    config_path = _normalize_path(args.config_path, base_dirs=[Path.cwd(), REPO_ROOT])
    config = _load_yaml(config_path)
    simulation = config['local'][args.key]['simulation']
    if simulation.get('robot_uids') != 'so101_openr2s' or simulation.get('control_mode') != 'pd_joint_pos':
        raise ValueError('Live SmolVLA requires SO101 and absolute pd_joint_pos')
    if simulation.get('sim_config', {}).get('control_freq') != 20:
        raise ValueError('Live SmolVLA requires 20 Hz simulation control')
    if not args.output_dir:
        args.output_dir = str(REPO_ROOT/'outputs/so101_inference'/
                              (time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]))
    instruction = args.instruction or args.lerobot_task or simulation.get('task_description')
    if not instruction:
        raise ValueError('Scene/model task instruction is missing')
    if args.object_placements_json_path:
        placements = _load_json_or_yaml(Path(args.object_placements_json_path))
        simulation['object_placements'] = _deep_merge(simulation['object_placements'], placements)
    if args.scene:
        simulation['scene_json_path'] = str(_normalize_path(args.scene, base_dirs=[REPO_ROOT, Path.cwd()]))
    from openreal2sim.learning.so101.day2_home import set_sim_home
    set_sim_home(simulation)
    # Recorder snapshots contain the float32 PhysX readback. Canonicalize
    # only bit-identical simulator poses before comparing batch settings.
    for key, _ in getattr(args, "batch_slot", []):
        other = config["local"][key]["simulation"]
        if np.array_equal(np.asarray(other.get("robot_init_qpos"), dtype=np.float32),
                          np.asarray(simulation["robot_init_qpos"], dtype=np.float32)):
            other["robot_init_qpos"] = simulation["robot_init_qpos"].copy()
    # Persist geometry overrides for both task evaluation and later replay.
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output/'run_manifest.json').exists():
        raise FileExistsError('Use a new --output_dir for each live inference run')
    simulation['task_description'] = instruction
    effective = output/'runtime_config.yaml'
    effective.write_text(yaml.safe_dump(config, sort_keys=False))
    scene_path = _normalize_path(simulation['scene_json_path'], base_dirs=[REPO_ROOT, Path.cwd()])
    return ReplayContext(npz_path=output/'smolvla_live.npz', payload={'live_policy': True},
        runtime_config_path=effective, runtime_config=config, runtime_request=None,
        scene_path=scene_path, key=args.key, task_object_id=simulation.get('manip_object_id', 'blue_cube'),
        task_type=config['local'][args.key].get('task_type','pick_and_place'), instruction=instruction, object_placements=None)


def _build_simulation_config(context: ReplayContext) -> dict[str, Any]:
    config = context.runtime_config
    if config is None:
        raise RuntimeError("Runtime config is required to build replay env kwargs.")

    global_sim = (
        config.get("global", {}).get("simulation", {})
        if isinstance(config.get("global"), dict)
        else {}
    )
    local_sim = (
        config.get("local", {}).get(context.key, {}).get("simulation", {})
        if isinstance(config.get("local"), dict)
        else {}
    )
    if not isinstance(global_sim, dict):
        global_sim = {}
    if not isinstance(local_sim, dict):
        local_sim = {}
    if local_sim.get("robot_uids") == "so101_openr2s":
        return copy.deepcopy(local_sim)
    return _deep_merge(global_sim, local_sim)


def _joint_replay_data(context, args, sim_cfg):
    """Validate already-converted radians and the recorded control-step alignment."""
    payload = context.payload
    if payload.get('live_policy'):
        return None, None
    mode = getattr(args, "replay_mode", "action")
    if "state_rad" not in payload:
        if mode != "action":
            raise ValueError("state/kinematic replay requires a SO101 state_rad recording")
        return None, np.asarray(payload.get("action"), dtype=np.float32)
    if sim_cfg.get("robot_uids") != "so101_openr2s" or (args.control_mode or sim_cfg.get("control_mode")) != "pd_joint_pos":
        raise ValueError("SO101 joint recordings require robot_uids=so101_openr2s and pd_joint_pos")
    states = np.asarray(payload["state_rad"], dtype=np.float32)
    commands = np.asarray(payload["action_rad"], dtype=np.float32)
    timestamps = np.asarray(payload["timestamp_s"], dtype=np.float64)
    if commands.ndim != 2 or commands.shape[1] != 6 or not len(commands) or states.shape != (len(commands)+1, 6):
        raise ValueError("Expected (T,6) action_rad and (T+1,6) state_rad, T>0")
    if not all(np.isfinite(a).all() for a in (states, commands, timestamps)):
        raise ValueError("Nonfinite SO101 recording")
    rate = float(sim_cfg["sim_config"]["control_freq"])
    if timestamps.shape != (len(states),) or not np.allclose(np.diff(timestamps), 1/rate, atol=1e-5, rtol=0):
        raise ValueError("SO101 timestamps must match the configured control frequency")
    return states, commands if mode == "action" else states[1:]


def _so101_initial_qpos(states, mode, clip_initial=True):
    import xml.etree.ElementTree as ET
    tree = ET.parse(REPO_ROOT / "assets/robots/so101/so101.urdf")
    names = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
    limits = np.array([[float(tree.find(f"joint[@name='{name}']/limit").get(b))
                        for b in ("lower", "upper")] for name in names])
    q = np.asarray(states[0], dtype=np.float64)
    outside = (q < limits[:, 0]) | (q > limits[:, 1])
    if np.any(outside):
        details = "; ".join(
            f"{names[i]}={np.degrees(q[i]):.6f} deg, URDF=[{np.degrees(limits[i, 0]):.6f}, {np.degrees(limits[i, 1]):.6f}] deg"
            for i in np.flatnonzero(outside)
        )
        if mode != "kinematic" and not clip_initial:
            raise ValueError(
                "Recorded initial pose exceeds SO101 URDF limits: " + details +
                ". Initial clipping was disabled; remove --no-clip_initial_to_urdf to use the default physical replay, "
                "or use --replay_mode kinematic for exact recorded poses without physics."
            )
        # Valid loader reset. Kinematic mode sets the exact recorded pose after reset.
        result = q.copy()
        result[outside] = np.clip(q, limits[:, 0]+1e-6, limits[:, 1]-1e-6)[outside]
        if mode != "kinematic":
            _warn("Initial-pose clipping to URDF limits: " + details)
            _warn("Initial adjustment (executed minus recorded), deg: " +
                  np.array2string(np.degrees(result-q), precision=6) +
                  ". Source recording/URDF limits unchanged; subsequent PD commands retain normal limit clipping.")
        return result.tolist()
    return q.tolist()


def _set_kinematic_qpos(env, q):
    import torch
    robot = env.unwrapped.agent.robot
    robot.set_qpos(torch.as_tensor(q, device=env.device, dtype=torch.float32)[None])
    robot.set_qvel(torch.zeros_like(robot.get_qvel()))
    if env.unwrapped.gpu_sim_enabled:
        env.unwrapped.scene._gpu_apply_all()
        env.unwrapped.scene.px.gpu_update_articulation_kinematics()
        env.unwrapped.scene._gpu_fetch_all()
    _sync_controller_targets_to_current_state(env.unwrapped)


def _build_env_kwargs(
    context: ReplayContext,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], Path | None, dict[str, Any]]:
    sim_cfg = _build_simulation_config(context)
    from openreal2sim.simulation.so101_wrist import configure_wrist
    profile = getattr(args, "wrist_pose", None)
    if sim_cfg.get("robot_uids") == "so101_openr2s":
        configure_wrist(sim_cfg, profile)
    if context.payload.get('live_policy'):
        from dataclasses import replace
        from openreal2sim.learning.so101.live_policy import batch_cases, live_scene_task
        kwargs, geometry = live_scene_task(context.key, str(context.runtime_config_path))
        configure_wrist(kwargs, profile)
        if getattr(args, 'batch_slot', None):
            keys = [context.key, *(key for key, _ in args.batch_slot)]
            context.payload['batch_cases'] = batch_cases(context.runtime_config, keys, args.seed, env_kwargs=kwargs)
        kwargs.update(num_envs=1+len(getattr(args, 'batch_slot', [])), obs_mode='rgb', render_mode=None if args.headless else 'human',
            sim_backend=args.sim_backend, render_backend=args.render_backend,
            viewer_camera_configs={'viewer': {'width': args.window_width, 'height': args.window_height}},
            relaxed=getattr(args, 'relaxed', False), geometry=replace(geometry, episode_timeout_s=args.max_steps/20))
        return kwargs, sim_cfg, None, dict(requested_control_mode='pd_joint_pos', settle_steps=0,
                                         gripper_open_signal=None)
    config_dir = context.runtime_config_path.parent if context.runtime_config_path is not None else REPO_ROOT

    lighting_profile_cfg = _normalize_path(
        sim_cfg.get("lighting_profile_config"),
        base_dirs=[config_dir, REPO_ROOT],
    )
    hand_pose_cfg_path = _normalize_path(
        sim_cfg.get("hand_pose_config"),
        base_dirs=[config_dir, REPO_ROOT],
    )
    hand_contact_cfg_path = _normalize_path(
        sim_cfg.get("hand_contact_config"),
        base_dirs=[config_dir, REPO_ROOT],
    )
    hand_controller_cfg_path = _normalize_path(
        sim_cfg.get("hand_controller_config"),
        base_dirs=[config_dir, REPO_ROOT],
    )
    teleop_profile_cfg_path = _normalize_path(
        sim_cfg.get("teleop_profile_config"),
        base_dirs=[config_dir, REPO_ROOT],
    )

    lighting_config = None
    if isinstance(sim_cfg.get("lighting_config"), dict):
        lighting_config = copy.deepcopy(sim_cfg["lighting_config"])
    elif isinstance(sim_cfg.get("lighting"), dict):
        lighting_config = copy.deepcopy(sim_cfg.get("lighting"))
    elif sim_cfg.get("lighting_profile") and lighting_profile_cfg is not None and lighting_profile_cfg.exists():
        lighting_config = _load_named_profile(
            lighting_profile_cfg,
            str(sim_cfg.get("lighting_profile")),
            scope="Lighting",
        )

    hand_contact = None
    if sim_cfg.get("hand_contact_profile") and hand_contact_cfg_path is not None and hand_contact_cfg_path.exists():
        hand_contact = _load_named_profile(
            hand_contact_cfg_path,
            str(sim_cfg.get("hand_contact_profile")),
            scope="HandContact",
        )

    hand_controller = None
    if (
        sim_cfg.get("hand_controller_profile")
        and hand_controller_cfg_path is not None
        and hand_controller_cfg_path.exists()
    ):
        hand_controller = _load_named_profile(
            hand_controller_cfg_path,
            str(sim_cfg.get("hand_controller_profile")),
            scope="HandController",
            summary_fields=("stiffness", "damping", "force_limit", "friction"),
        )

    teleop_profile = None
    if sim_cfg.get("teleop_profile") and teleop_profile_cfg_path is not None and teleop_profile_cfg_path.exists():
        teleop_profile = _load_named_profile(
            teleop_profile_cfg_path,
            str(sim_cfg.get("teleop_profile")),
            scope="Teleop",
        )

    object_placements = context.object_placements
    if object_placements is None:
        object_placements = copy.deepcopy(sim_cfg.get("object_placements"))

    viewer_camera_configs = {
        "viewer": {
            "width": int(args.window_width),
            "height": int(args.window_height),
        }
    }

    env_kwargs: dict[str, Any] = {
        "scene_json_path": str(context.scene_path),
        "num_envs": 1,
        "obs_mode": "state",
        "render_mode": "human",
        "render_backend": args.render_backend,
        "sim_backend": args.sim_backend,
        "viewer_camera_configs": viewer_camera_configs,
        # Match unified proxy runtime: RC5 replay must not inject reset-time hand noise.
        "robot_init_qpos_noise": 0.0,
        "robot_uids": sim_cfg.get("robot_uids", "panda"),
        "control_mode": args.control_mode or sim_cfg.get("control_mode", DEFAULT_CONTROL_MODE),
        "cameras_config": copy.deepcopy(sim_cfg.get("cameras_config", sim_cfg.get("cameras"))),
        "lighting_config": lighting_config,
        "hand_visual_profile": copy.deepcopy(sim_cfg.get("hand_visual_profile")),
        "robot_base_pose": sim_cfg.get("robot_base_pose"),
        "robot_init_qpos": sim_cfg.get("robot_init_qpos"),
        "object_material": sim_cfg.get("object_material"),
        "hand_contact": hand_contact,
        "hand_controller": hand_controller,
        "object_spawn_clearance": sim_cfg.get("object_spawn_clearance"),
        "bg_collision_mode": sim_cfg.get("bg_collision_mode", "nonconvex"),
        "bg_use_decimated_collision_mesh": bool(sim_cfg.get("bg_use_decimated_collision_mesh", False)),
        "bg_collision_mesh": sim_cfg.get("bg_collision_mesh", "background_registered_collision.glb"),
        "bg_visual_mesh": sim_cfg.get("bg_visual_mesh"),
        "obj_collision_mode": sim_cfg.get("obj_collision_mode", "coacd"),
        "physx_contact_offset": sim_cfg.get("physx_contact_offset"),
        "physx_rest_offset": sim_cfg.get("physx_rest_offset"),
        "placement_mode": sim_cfg.get("placement_mode", "fixed"),
        "object_placements": object_placements,
        "random_placement": sim_cfg.get("random_placement"),
        "auto_placement": bool(sim_cfg.get("auto_placement", True)),
        "include_objects": sim_cfg.get("include_objects"),
        "exclude_objects": sim_cfg.get("exclude_objects"),
        "manip_object_id": sim_cfg.get("manip_object_id", context.task_object_id),
        "target_object_id": sim_cfg.get("target_object_id"),
        "task_description": context.instruction,
        # Startup stabilization is reproduced externally to match the unified runtime.
        "settle_steps": 0,
        "lift_height": sim_cfg.get("lift_height"),
        "finger_length": sim_cfg.get("finger_length"),
        "sim_ground_offset": sim_cfg.get("sim_ground_offset"),
        "robot_base_pose_z_auto": bool(sim_cfg.get("robot_base_pose_z_auto", True)),
    }

    for name in ("sensor_configs", "so101_wrist_profile", "sim_config", "scene_z_offset", "render_camera_eye", "render_camera_target", "arm_controller"):
        if name in sim_cfg:
            env_kwargs[name] = copy.deepcopy(sim_cfg[name])
    if sim_cfg.get("robot_uids") == "so101_openr2s":
        env_kwargs["hand_controller"] = copy.deepcopy(sim_cfg.get("hand_controller") or dict(stiffness=100, damping=10, force_limit=.5))
        env_kwargs["hand_contact"] = copy.deepcopy(sim_cfg.get("hand_contact"))
    states, _ = _joint_replay_data(context, args, sim_cfg)
    if states is not None:
        env_kwargs["robot_init_qpos"] = _so101_initial_qpos(states, getattr(args, "replay_mode", "action"),
                                                               getattr(args, "clip_initial_to_urdf", True))
    cleaned_env_kwargs = {key: value for key, value in env_kwargs.items() if value is not None}
    startup_cfg = {
        "requested_control_mode": cleaned_env_kwargs.get("control_mode"),
        "settle_steps": 0 if states is not None else int(sim_cfg.get("settle_steps", 0) or 0),
        "gripper_open_signal": None if not isinstance(teleop_profile, dict) else teleop_profile.get("gripper_open_signal"),
    }
    return cleaned_env_kwargs, sim_cfg, hand_pose_cfg_path, startup_cfg


def _normalize_video_frame(frame: Any) -> np.ndarray:
    if frame is None:
        raise RuntimeError("Captured video frame is None.")
    if hasattr(frame, "detach") and callable(frame.detach):
        frame = frame.detach().cpu().numpy()
    frame = np.asarray(frame)
    if frame.ndim == 4:
        frame = frame[0]
    if frame.ndim != 3:
        raise RuntimeError(f"Expected HxWxC frame, got shape={frame.shape}")
    if frame.shape[-1] == 4:
        frame = frame[..., :3]
    if frame.dtype != np.uint8:
        if np.issubdtype(frame.dtype, np.floating):
            frame = (frame * 255.0).clip(0, 255).astype(np.uint8)
        else:
            frame = frame.clip(0, 255).astype(np.uint8)
    return frame


def _decode_payload_video_frame(frame: Any) -> np.ndarray:
    if isinstance(frame, np.ndarray) and frame.ndim == 1 and frame.dtype == np.uint8:
        decoded = imageio.imread(io.BytesIO(frame.tobytes()))
        return _normalize_video_frame(decoded)
    if isinstance(frame, (bytes, bytearray)):
        decoded = imageio.imread(io.BytesIO(bytes(frame)))
        return _normalize_video_frame(decoded)
    return _normalize_video_frame(frame)


def _capture_base_camera_frame(env: Any) -> np.ndarray:
    env.unwrapped.scene.update_render()
    env.unwrapped.capture_sensor_data()
    sensor = env.unwrapped.scene.sensors.get("base_camera")
    if sensor is None:
        raise RuntimeError("base_camera sensor is not available; cannot capture replay video frame.")
    obs = sensor.get_obs(rgb=True, depth=False, position=False, segmentation=False)
    frame = obs.get("rgb", obs.get("Color"))
    return _normalize_video_frame(frame)



def _create_video_buffers(args, root, fps, codec, output_params):
    """The disabled default must create no queues, files, threads, or encoders."""
    if not args.enable_video_capture or not (args.save_video or args.save_gif):
        return None, None
    from openreal2sim.learning.so101.dataset_io.streaming import StreamingVideoBuffer
    kwargs = dict(fps=fps, codec=codec, output_params=output_params)
    sensor = StreamingVideoBuffer(root, **kwargs)
    try:
        spectator = (StreamingVideoBuffer(root, **kwargs)
                     if args.save_viewer_video and not args.headless else None)
    except BaseException:
        sensor.close()
        raise
    return sensor, spectator


def _capture_sensor_video_frame(env, live=None):
    if live is None:
        return _capture_base_camera_frame(env)
    from PIL import Image, ImageOps
    # These are owned snapshots from reset/step, already sent to the model and
    # automatic recorder. Do not render the policy sensors a second time.
    data = live.observation['sensor_data']
    front = data['base_camera']['rgb'][0]
    wrist = np.array(ImageOps.pad(Image.fromarray(data['wrist_camera']['rgb'][0]),
                                 (front.shape[1], front.shape[0])))
    return np.concatenate([front, wrist], axis=1)


def _capture_viewer_frame(viewer: Any) -> np.ndarray:
    """Same Color target as RC5 OrbitVideoRecorder; scene view without UI panels."""
    rgba = np.asarray(viewer.window.get_picture("Color"))
    if rgba.ndim != 3 or rgba.shape[-1] not in (3, 4) or not np.isfinite(rgba).all():
        raise ValueError("Viewer must produce finite HxWxRGB(A) frames")
    return _normalize_video_frame(rgba).copy()


def _append_viewer_frame(frames: Any, viewer: Any) -> None:
    frame = _capture_viewer_frame(viewer)
    if frames.shape is not None and frame.shape != frames.shape:
        from PIL import Image, ImageOps
        h, w, _ = frames.shape
        # Window resizing must not break export or distort the robot's proportions.
        frame = np.array(ImageOps.pad(Image.fromarray(frame), (w, h)))
    frames.append(frame)


def _key_down_any(window: Any, *names: str) -> bool:
    for name in names:
        try:
            if hasattr(window, "key_press") and window.key_press(name):
                return True
        except Exception:
            pass
        try:
            if window.key_down(name):
                return True
        except Exception:
            continue
    return False


class _X11FunctionKeys(FocusedFunctionKeys, Plugin):
    """Attach the lightweight input reader to the viewer's close lifecycle."""


def _viewer_function_key_pressed_once(viewer: Any, key_states: dict[str, bool], key: str) -> bool:
    for alias in (key, key.lower()):
        try:
            down = bool(viewer.window.key_down(alias) or viewer.window.key_press(alias))
            before = key_states.get(key, False)
            key_states[key] = down
            return down and not before
        except (RuntimeError, AttributeError):
            pass
    reader = getattr(viewer, "_replay_function_keys", None)
    if reader is None:
        try:
            reader = _X11FunctionKeys()
            reader.init(viewer)
            viewer.plugins = [*viewer.plugins, reader]
            print("[Replay] Function keys: X11 fallback (SAPIEN has no named F-key support).")
        except (OSError, RuntimeError) as exc:
            _warn(f"Function keys unavailable: {exc}. Use the Scene axes checkbox and selector.")
            reader = False
        viewer._replay_function_keys = reader
    return bool(reader and reader.pressed(key))


def _viewer_key_pressed_once(viewer: Any, key_states: dict[str, bool], key: str) -> bool:
    window = getattr(viewer, "window", None)
    if window is None:
        return False
    try:
        if key.startswith("F") and key[1:].isdigit() and 1 <= int(key[1:]) <= 25:
            return _viewer_function_key_pressed_once(viewer, key_states, key)
        elif len(key) == 1 and key.isalpha():
            is_pressed = _key_down_any(window, key.lower(), key.upper())
        else:
            is_pressed = _key_down_any(window, key)
    except Exception:
        is_pressed = False
    was_pressed = bool(key_states.get(key, False))
    key_states[key] = is_pressed
    return is_pressed and not was_pressed


class _ReplaySceneAxes(Plugin):
    """Render frame axes or world directions at the base in the GUI only."""

    frames = ("world_at_base", "base", "world", "both")
    frame_labels = ["WORLD directions at base (config XY)", "Robot BASE directions",
                    "WORLD at (0, 0, 0)", "WORLD + BASE origins"]

    def __init__(self, base_pose, *, visible=False, frame="world_at_base", scale=.2):
        self.base_pose = base_pose
        self.visible = visible
        self.frame = frame
        self.scale = scale
        self.ui_window = None
        self.render_scene = None
        self.nodes = {}

    def attach(self, viewer: Any) -> None:
        if self in viewer.plugins:
            return
        self.init(viewer)
        # SAPIEN's default plugin list is shared across Viewer constructors.
        viewer.plugins = [*viewer.plugins, self]

    def init(self, viewer: Any) -> None:
        from sapien import internal_renderer as R

        super().init(viewer)
        self.notify_scene_change()
        self.ui_window = (R.UIWindow().Label("Scene axes")
            .Pos(16, max(16, int(viewer.window.size[1]) - 230)).Size(420, 210)
            .append(R.UICheckbox().Label("Show axes (F8)").Bind(self, "visible"),
                    R.UIOptions().Label("Directions (F7)").Style("select")
                        .BindItems(self, "frame_labels").BindIndex(self, "frame_index"),
                    R.UIDisplayText().Text("+X: red   +Y: green   +Z: blue"),
                    R.UIDisplayText().Text("Object config XY is in WORLD coordinates."),
                    R.UIDisplayText().Text("World at base: direction arrows, not a new zero."),
                    R.UIDisplayText().Bind(lambda: "Base / arrow anchor in world [m]:\n" +
                        np.array2string(np.asarray(self.base_pose().p), precision=4))))

    @property
    def frame_index(self):
        return self.frames.index(self.frame)

    @frame_index.setter
    def frame_index(self, index):
        self.frame = self.frames[int(index)]

    def notify_scene_change(self) -> None:
        self.clear_scene()
        if not self.viewer.scenes:
            return
        self.render_scene = self.viewer.render_scene
        points, colors = [], []
        for axis in range(3):
            direction = np.eye(3)[axis]
            side = np.eye(3)[1 if axis == 0 else 0]
            color = [*direction, 1.]
            for begin, end in ((np.zeros(3), direction),
                               (direction, .88 * direction + .06 * side),
                               (direction, .88 * direction - .06 * side)):
                points.extend([*begin, *end])
                colors.extend(color * 2)
        # Create all primitives before the recorder's first sensor capture.
        # GPU camera batches forbid later topology changes; F8 only hides/shows
        # existing line sets, and a replay reset rebuilds the entire scene.
        lines = self.viewer.renderer_context.create_line_set(points, colors)
        for frame in ("world_at_base", "base", "world"):
            node = self.render_scene.add_line_set(lines)
            node.line_width = 3
            self.nodes[frame] = node
        self.after_render()

    def cycle_frame(self) -> None:
        self.frame = self.frames[(self.frames.index(self.frame) + 1) % len(self.frames)]

    def get_ui_windows(self):
        return [self.ui_window] if self.ui_window is not None else []

    def before_render(self) -> None:
        import sapien

        for frame, node in self.nodes.items():
            show = self.frame == frame or (self.frame == "both" and frame in ("base", "world"))
            if self.visible and show:
                pose = (self.base_pose() if frame == "base" else
                        sapien.Pose(self.base_pose().p) if frame == "world_at_base" else sapien.Pose())
                node.set_position(pose.p)
                node.set_rotation(pose.q)
                node.set_scale([self.scale] * 3)
            else:
                self._hide(node)

    @staticmethod
    def _hide(node) -> None:
        # LineSetObject has no visibility property. Collapse and move it outside
        # camera clipping planes so even its origin cannot leave a sensor pixel.
        node.set_scale([0, 0, 0])
        node.set_position([0, 0, -1e6])

    def after_render(self) -> None:
        # env.step / recorder / base-camera video run outside viewer.render().
        for node in self.nodes.values():
            self._hide(node)

    def clear_scene(self) -> None:
        if self.render_scene is not None:
            for node in self.nodes.values():
                self.render_scene.remove_node(node)
        self.nodes = {}
        self.render_scene = None

    def close(self) -> None:
        self.clear_scene()
        self.ui_window = None


class _CameraPanel(Plugin):
    """Spectator controls shared by the laboratory scene and the policy viewer."""
    cameras = (("1", "base_camera", "Front camera view"),
               ("2", "wrist_camera", "Wrist camera view (follow)"),
               ("3", "free", "Free camera"))

    def __init__(self):
        self.camera_requested = None
        self.ui_window = None

    def attach(self, viewer):
        if self in viewer.plugins:
            return
        self.init(viewer)
        viewer.plugins = [*viewer.plugins, self]

    def init(self, viewer):
        super().init(viewer)
        self.ui_window = self.build_window(viewer)

    def camera_buttons(self, *, shortcuts=False):
        from sapien import internal_renderer as R
        return [R.UIButton().Label(f"{key}  {label}" if shortcuts else label)
                .Callback(lambda _, camera=name: self.request_camera(camera))
                for key, name, label in self.cameras]

    def build_window(self, viewer):
        from sapien import internal_renderer as R
        return (R.UIWindow().Label("SmolVLA cameras").Id("so101_day3")
                .Pos(max(8, int(viewer.window.size[0]) - 256), 16).Size(240, 150)
                .append(*self.camera_buttons(shortcuts=True), R.UIDisplayText().Text("Q  Quit")))

    def request_camera(self, name):
        self.camera_requested = name

    def apply_camera_request(self, env, viewer):
        # Apply after rendering, outside the UI callback.
        if self.camera_requested:
            _set_live_camera(env, viewer, self.camera_requested)
            self.camera_requested = None

    def get_ui_windows(self):
        return [self.ui_window] if self.ui_window is not None else []

    def close(self):
        self.ui_window = None


class _LivePolicyPanel(_CameraPanel):
    """Existing SAPIEN UI, with changes applied only at an explicit episode reset."""
    labels = ['Fixed: first K actions', 'RTC: guided overlapping chunks']

    def __init__(self, live, args):
        super().__init__()
        self.live, self.args = live, args
        self.mode_index = int(args.action_chunk_mode == 'rtc')
        self.k = live.protocol['action_steps']
        self.delay = args.rtc_delay_steps
        self.prefix = args.rtc_prefix_steps or 0
        self.apply_requested = False
        self.error = ''

    def build_window(self, viewer):
        from sapien import internal_renderer as R
        return (R.UIWindow().Label('SmolVLA inference').Pos(450, 16).Size(650, 540)
            .append(R.UIDisplayText().Text('Checkpoint: '+Path(self.live.model['checkpoint']).parent.name+
                                         ' | SHA256: '+self.live.model['model_sha256'][:12]),
                R.UIDisplayText().Bind(self.status),
                R.UIOptions().Label('Next mode').Style('select').BindItems(self, 'labels').BindIndex(self, 'mode_index'),
                R.UIInputInt().Label('K: actions per query').Bind(self, 'k'),
                R.UIInputInt().Label('RTC delay [steps]').Bind(self, 'delay'),
                R.UIInputInt().Label('RTC prefix [0 = auto]').Bind(self, 'prefix'),
                R.UIButton().Label('Apply and reset (paused)').Callback(self.request_apply),
                *self.camera_buttons(),
                R.UIDisplayText().Bind(lambda: self.error),
                R.UIDisplayText().Text('n: run | SPACE: pause/step | r: reset | v: save'),
                R.UIDisplayText().Text('F7/F8: axes | F9: boundary | F10: discard | q: quit')))

    def request_apply(self, _):
        self.apply_requested = True

    def status(self):
        p = self.live.protocol
        r = self.live.last_reply or {}
        return (f"Active: {p['mode']} | H={p['chunk_size']} K={p['action_steps']} | "
                f"step={r.get('step', -1)+1}\n"
                f"Chunk: query={r.get('query_step', '-')} index={r.get('chunk_index', '-')} | "
                f"last query={self.live.last_query_wall_s:.3f}s\n"
                f"Full task success: {self.live.last_info.get('success', False)}")

    def apply_settings(self):
        h = self.live.model['chunk_size']
        if not 1 <= self.k <= h or (self.mode_index == 1 and self.k == h):
            self.error = f'K must be 1..{h}; RTC requires K < H.'
            return False
        prefix = min(self.k, h-self.k) if self.prefix == 0 else self.prefix
        if self.mode_index == 1 and (not 1 <= prefix <= h-self.k or not 0 <= self.delay < self.k or self.delay > prefix):
            self.error = 'RTC: 1 <= prefix <= H-K; 0 <= delay < K; delay <= prefix.'
            return False
        self.args.action_chunk_mode = 'rtc' if self.mode_index else 'fixed'
        self.args.action_steps = self.k
        self.args.rtc_delay_steps = self.delay if self.mode_index else 0
        self.args.rtc_prefix_steps = (self.prefix or None) if self.mode_index else None
        if not self.mode_index:
            self.args.rtc_guidance_weight = 10.
            self.args.rtc_prefix_schedule = 'exp'
        self.error = ''
        return True


def _refresh_viewer(env: Any, viewer: Any) -> None:
    if viewer is not None:
        # Only the spectator window follows here. Sensor mount/extrinsics and
        # the owned policy observation from env.step are never modified.
        follow = getattr(viewer, "_so101_follow_camera", None)
        if follow is not None:
            camera = env.unwrapped.scene.sensors[follow].camera
            viewer.set_camera_pose(camera.get_global_pose().sp)
        try:
            env.render_human()
            return
        except Exception:
            pass
    try:
        env.unwrapped.scene.update_render()
    except Exception:
        pass
    try:
        viewer.notify_render_update()
    except Exception:
        pass
    try:
        if getattr(viewer, "window", None) is not None:
            viewer.render()
    except Exception:
        pass


def _resolve_replay_output_paths(
    context: ReplayContext,
    sim_cfg: Mapping[str, Any],
    args: argparse.Namespace,
) -> tuple[Path | None, Path | None, int, str | None, list[str] | None]:
    base_output_dir = (
        _normalize_path(args.output_dir, base_dirs=[Path.cwd(), REPO_ROOT, context.npz_path.parent])
        if args.output_dir
        else (Path.cwd() / "outputs" / "replay").resolve()
    )
    if base_output_dir is not None:
        base_output_dir.mkdir(parents=True, exist_ok=True)

    video_cfg = sim_cfg.get("video") if isinstance(sim_cfg.get("video"), dict) else {}
    recording_fps = sim_cfg.get("sim_config", {}).get("control_freq") if "state_rad" in context.payload or context.payload.get("live_policy") else None
    default_video_fps = int(sim_cfg.get("video_fps") or video_cfg.get("fps") or recording_fps or DEFAULT_VIDEO_FPS)
    video_fps = int(args.video_fps or default_video_fps)
    video_format = str(args.video_format or video_cfg.get("format") or DEFAULT_VIDEO_FORMAT).lstrip(".")
    video_codec = args.video_codec if args.video_codec is not None else video_cfg.get("codec", DEFAULT_VIDEO_CODEC)
    output_params = video_cfg.get("output_params")
    if video_format.lower() == "mp4" and video_codec == "ffv1":
        if args.video_codec is not None:
            raise ValueError("FFV1 requires --video_format mkv; MP4 uses H.264 (--video_codec auto).")
        # An explicit MP4 override must not inherit an incompatible lossless preset.
        video_codec, output_params = "auto", None
    if output_params is not None:
        output_params = [str(item) for item in output_params]

    basename = args.video_basename or f"{context.npz_path.stem}__replay"
    video_path = None
    gif_path = None
    if args.enable_video_capture and args.save_video and base_output_dir is not None:
        video_path = base_output_dir / f"{basename}.{video_format}"
    if args.enable_video_capture and args.save_gif and base_output_dir is not None:
        gif_path = base_output_dir / f"{basename}.gif"

    return video_path, gif_path, video_fps, video_codec, output_params


def _resolve_embedded_bundle_extract_dir(npz_path: Path) -> Path:
    return npz_path.with_suffix("")


def _extract_embedded_runtime_bundle(context: ReplayContext) -> tuple[Path, Path]:
    embedded_runtime_config_yaml = context.payload.get("embedded_runtime_config_yaml")
    embedded_runtime_request_json = context.payload.get("embedded_runtime_request_json")
    if not isinstance(embedded_runtime_config_yaml, str) or not embedded_runtime_config_yaml.strip():
        raise RuntimeError(
            "Cannot extract embedded runtime bundle because embedded_runtime_config_yaml is missing."
        )
    if not isinstance(embedded_runtime_request_json, str) or not embedded_runtime_request_json.strip():
        raise RuntimeError(
            "Cannot extract embedded runtime bundle because embedded_runtime_request_json is missing."
        )
    output_dir = _resolve_embedded_bundle_extract_dir(context.npz_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    runtime_config_path = output_dir / "runtime_config.yaml"
    runtime_request_path = output_dir / "runtime_request.json"
    runtime_config_path.write_text(str(embedded_runtime_config_yaml), encoding="utf-8")
    runtime_request_path.write_text(str(embedded_runtime_request_json), encoding="utf-8")
    print(f"[EmbeddedBundle] Extracted runtime_config.yaml -> {runtime_config_path}")
    print(f"[EmbeddedBundle] Extracted runtime_request.json -> {runtime_request_path}")
    return runtime_config_path, runtime_request_path


def _flush_video_buffer_to_file(
    video_frames: list[np.ndarray],
    video_path: Path,
    video_fps: int,
    video_codec: str | None,
    video_output_params: list[str] | None,
) -> Path | None:
    from openreal2sim.learning.so101.dataset_io.streaming import StreamingVideoBuffer
    if isinstance(video_frames, StreamingVideoBuffer):
        return video_frames.export(video_path)
    if len(video_frames) == 0:
        print("[ReplayVideo] Buffer is empty; skipping video save.")
        return None
    video_frames = _ensure_uniform_video_frame_sizes(video_frames)
    from openreal2sim.learning.so101.dataset_io.video_acceleration import (
        ffmpeg_binary, select_h264_encoder, video_mode,
    )
    from openreal2sim.learning.so101.dataset_io.video_queue import nvenc_sessions
    video_path.parent.mkdir(parents=True, exist_ok=True)
    partial = video_path.with_name(video_path.stem + ".partial" + video_path.suffix)
    codec = video_codec or "auto"
    with ExitStack() as stack:
        is_gif = video_path.suffix.lower() == ".gif"
        h, w, _ = video_frames[0].shape
        encoded_shape = (h + h % 2, w + w % 2, 3)
        if not is_gif and (codec == "h264_nvenc" or (codec == "auto" and video_mode() != "cpu")):
            stack.enter_context(nvenc_sessions())
        if not is_gif and codec in ("auto", "h264_nvenc"):
            # Use the same FFmpeg binary for the hardware probe and imageio writer.
            os.environ["IMAGEIO_FFMPEG_EXE"] = ffmpeg_binary()
            codec = select_h264_encoder([encoded_shape], backend="ffmpeg",
                                       mode="nvenc" if codec == "h264_nvenc" else None)
        writer_kwargs: dict[str, Any] = {"fps": int(video_fps)}
        if not is_gif:
            writer_kwargs.update(macro_block_size=None, codec=codec, quality=None)
            params = []
            if codec in ("h264_nvenc", "libx264"):
                params = (["-preset", "fast", "-cq", "20", "-rc", "vbr", "-b:v", "0"]
                          if codec == "h264_nvenc" else ["-preset", "veryfast", "-crf", "20"])
                writer_kwargs["pixelformat"] = "yuv420p"
                if video_path.suffix.lower() == ".mp4":
                    params += ["-movflags", "+faststart"]
            elif codec == "ffv1":
                writer_kwargs["pixelformat"] = "bgr0"
            writer_kwargs["output_params"] = params + list(video_output_params or [])
        print(f"[ReplayVideo] Saving {len(video_frames)} frames, codec={codec}: {video_path}", flush=True)
        writer = imageio.get_writer(str(partial), **writer_kwargs)
        try:
            for frame in video_frames:
                if not is_gif and codec in ("h264_nvenc", "libx264") and frame.shape != encoded_shape:
                    frame = np.pad(frame, ((0, h % 2), (0, w % 2), (0, 0)), mode="edge")
                writer.append_data(frame)
        finally:
            writer.close()
        if not partial.exists() or partial.stat().st_size == 0:
            raise RuntimeError(f"Video encoder produced no output; source buffer retained: {video_path}")
        partial.replace(video_path)
    print(f"[ReplayVideo] Saved video: {video_path}", flush=True)
    return video_path


def _save_replay_video_outputs(sensor_frames, viewer_frames, video_path, gif_path, *,
                               video_fps, video_codec, video_output_params, gif_fps, gif_scale_width):
    """Keep policy-camera and spectator exports separate; never replace sensor RGB."""
    for suffix, frames in (("", sensor_frames), ("__viewer", viewer_frames)):
        if frames is None or len(frames) == 0:
            continue
        video = video_path.with_name(video_path.stem + suffix + video_path.suffix) if video_path else None
        gif = gif_path.with_name(gif_path.stem + suffix + gif_path.suffix) if gif_path else None
        if video is None and gif is None:
            continue
        temporary = video is None
        from openreal2sim.learning.so101.dataset_io.streaming import StreamingVideoBuffer
        temporary_suffix = (".tmp.mkv" if isinstance(frames, StreamingVideoBuffer)
                            and frames.codec == "ffv1" else ".tmp.mp4")
        source = video or gif.with_suffix(temporary_suffix)
        source = _flush_video_buffer_to_file(frames, source, video_fps=video_fps,
            video_codec="auto" if temporary else video_codec,
            video_output_params=None if temporary else video_output_params)
        if gif is not None and source is not None:
            _write_debug_video_gif_from_video(source, gif, fps=gif_fps, scale_width=gif_scale_width)
        if temporary and source is not None:
            source.unlink()


def _resize_video_frame_nearest(frame: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    if frame.ndim != 3:
        raise RuntimeError(f"Expected HxWxC frame for resize, got shape={frame.shape}")
    src_h, src_w = int(frame.shape[0]), int(frame.shape[1])
    if src_h == target_h and src_w == target_w:
        return frame
    if target_h <= 0 or target_w <= 0:
        raise RuntimeError(f"Invalid resize target={target_hw}")
    y_idx = np.linspace(0, src_h - 1, num=target_h).round().astype(np.int64)
    x_idx = np.linspace(0, src_w - 1, num=target_w).round().astype(np.int64)
    return frame[y_idx][:, x_idx]


def _ensure_uniform_video_frame_sizes(video_frames: list[np.ndarray]) -> list[np.ndarray]:
    from openreal2sim.learning.so101.live_policy import FrameSpool
    if isinstance(video_frames, FrameSpool):
        return video_frames  # Validated on append; iterate lazily during encoding.
    if len(video_frames) <= 1:
        return video_frames
    normalized_frames = [_normalize_video_frame(frame) for frame in video_frames]
    target_hw = (int(normalized_frames[0].shape[0]), int(normalized_frames[0].shape[1]))
    unique_shapes = sorted({tuple(int(dim) for dim in frame.shape) for frame in normalized_frames})
    if len(unique_shapes) == 1:
        return normalized_frames
    print(
        "[ReplayVideo] Mixed frame sizes detected in replay buffer; "
        f"resizing all frames to first-frame size HxW={target_hw[0]}x{target_hw[1]}. "
        f"Unique shapes={unique_shapes}"
    )
    return [_resize_video_frame_nearest(frame, target_hw) for frame in normalized_frames]


def _write_debug_video_gif_from_video(video_path: Path, gif_path: Path, *, fps: int, scale_width: int) -> Path:
    ffmpeg_exe = shutil.which("ffmpeg")
    if ffmpeg_exe is None:
        raise RuntimeError("ffmpeg was not found in PATH; cannot save GIF.")
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    filter_chain = (
        f"fps={int(fps)},scale={int(scale_width)}:-1:flags=lanczos,"
        "split[s0][s1];[s0]palettegen=stats_mode=full[p];"
        "[s1][p]paletteuse=dither=sierra2_4a"
    )
    command = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(video_path),
        "-vf",
        filter_chain,
        str(gif_path),
    ]
    print(f"[ReplayVideo] Saving GIF sidecar to {gif_path}")
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            "ffmpeg GIF generation failed.\n"
            f"command={' '.join(command)}\n"
            f"stdout={result.stdout}\n"
            f"stderr={result.stderr}"
        )
    print(f"[ReplayVideo] Saved GIF: {gif_path}")
    return gif_path


def _print_context_summary(
    context: ReplayContext,
    env_kwargs: Mapping[str, Any],
    startup_cfg: Mapping[str, Any],
) -> None:
    payload = context.payload
    actions = np.asarray(payload.get("action_rad", payload.get("action")), dtype=np.float32)
    images = payload.get("image")
    infos = payload.get("info")
    print("=" * 80)
    print("Robot Trajectory Replay Viewer")
    print("=" * 80)
    print(f"npz_path: {_repo_relative_or_self(context.npz_path)}")
    print(f"scene_path: {_repo_relative_or_self(context.scene_path)}")
    print(f"runtime_config_path: {_repo_relative_or_self(context.runtime_config_path) if context.runtime_config_path else None}")
    print(f"embedded_runtime_bundle_used: {context.embedded_runtime_bundle_used}")
    print(f"key: {context.key}")
    print(f"task_object_id: {context.task_object_id}")
    print(f"task_type: {context.task_type}")
    print(f"instruction: {context.instruction}")
    print(f"action_count: {actions.shape[0] if actions.ndim else 'live policy'}")
    print(f"image_count: {len(images) if isinstance(images, list) else 'n/a'}")
    print(f"info_count: {len(infos) if isinstance(infos, list) else 'n/a'}")
    print(f"control_mode: {env_kwargs.get('control_mode')}")
    print(f"robot_uids: {env_kwargs.get('robot_uids')}")
    print(f"placement_mode: {env_kwargs.get('placement_mode')}")
    print(f"startup_settle_steps: {startup_cfg.get('settle_steps')}")
    print("=" * 80)


def _set_live_camera(env, viewer, name='base_camera'):
    """Select spectator projection; wrist tracks its sensor until front/free."""
    from openreal2sim.simulation.maniskill.utils.viewer_orbit import CameraProjection
    if name == 'free':
        viewer._so101_follow_camera = None
        return
    camera = env.unwrapped.scene.sensors[name].camera
    projection = CameraProjection.from_intrinsic(camera.get_intrinsic_matrix()[0].cpu().numpy(),
        camera.width, camera.height, camera.near, camera.far)
    viewer.set_camera_pose(camera.get_global_pose().sp)
    projection.apply(viewer)
    viewer._so101_follow_camera = name if name == 'wrist_camera' else None


def _create_policy_env(kwargs, args):
    from openreal2sim.simulation.maniskill.so101_pickplace.env import SO101PickPlaceEnv

    class InteractiveSO101Env(SO101PickPlaceEnv):
        def _after_reconfigure(self, options):
            super()._after_reconfigure(options)
            if self.render_mode == 'human':
                if not hasattr(self, 'live_axes'):
                    self.live_axes = _ReplaySceneAxes(lambda: self.agent.robot.pose.sp,
                        visible=args.show_axes, frame=args.axes_frame, scale=args.axes_scale)
                # Called before reset's first RGB observation. SAPIEN freezes
                # scene topology when the first batched sensor frame is read.
                self.live_axes.attach(self._viewer)

    env = InteractiveSO101Env(**kwargs)
    env.episode_horizon = args.max_steps
    return env


def _run_replay(context: ReplayContext, args: argparse.Namespace) -> int:
    env_kwargs, sim_cfg, hand_pose_cfg_path, startup_cfg = _build_env_kwargs(context, args)
    _print_context_summary(context, env_kwargs, startup_cfg)
    if args.extract_embedded_bundle:
        _extract_embedded_runtime_bundle(context)

    live_mode = bool(context.payload.get('live_policy'))
    progress = f"[SR] batch {args.sr_batch} |" if getattr(args, "sr_batch", None) else "[Replay]"
    states, actions = _joint_replay_data(context, args, sim_cfg)
    step_count = args.max_steps if live_mode else len(actions)
    mode = getattr(args, "replay_mode", "action")
    from openreal2sim.simulation.so101_response import replay_response
    response = replay_response(context.payload, step_count, mode) if states is not None else None
    expected_dim = 6 if env_kwargs["robot_uids"] == "so101_openr2s" and env_kwargs["control_mode"] == "pd_joint_pos" else 7
    if not live_mode and (actions.ndim != 2 or actions.shape[1] != expected_dim or not np.isfinite(actions).all()):
        raise RuntimeError(f"Expected finite action array with shape (T, {expected_dim}), got shape={actions.shape}")
    print(f"[Replay] mode={mode}; physics={'disabled' if mode == 'kinematic' else 'PD dynamics'}; diagnostic viewer")

    video_path, gif_path, video_fps, video_codec, video_output_params = _resolve_replay_output_paths(
        context,
        sim_cfg,
        args,
    )

    if args.dry_run:
        print("[DryRun] Resolved replay context successfully.")
        print(f"[DryRun] video_path={video_path}")
        print(f"[DryRun] gif_path={gif_path}")
        return 0

    if live_mode:
        from openreal2sim.learning.so101.live_policy import LiveRollout
        env = _create_policy_env(env_kwargs, args)
    else:
        env = envs.OpenReal2SimEnv(**env_kwargs)
    viewer = None
    live = None
    policy_panel = None
    buffer_root = (video_path or gif_path).parent if (video_path or gif_path) else Path(args.output_dir or "outputs/replay")
    video_frames = viewer_frames = None
    video_capture_failed = False
    key_states: dict[str, bool] = {}
    autoplay = False
    completed = False
    saved_once = False
    step_index = 0
    done_observed = False
    last_playback_ts = 0.0
    clipped_steps = 0
    dataset_recorder = None
    scene_axes = _ReplaySceneAxes(lambda: env.unwrapped.agent.robot.pose.sp,
        visible=bool(getattr(args, "show_axes", False)), frame=getattr(args, "axes_frame", "world_at_base"),
        scale=float(getattr(args, "axes_scale", .2)))
    if live_mode and not args.headless:
        scene_axes = env.live_axes

    def _prepare_startup_state() -> None:
        if live_mode:
            options = dict(reconfigure=True)
            if live.cases is not None:
                options['cases'] = live.cases
            observation, _ = env.reset(seed=args.seed, options=options)
            from openreal2sim.learning.so101.day2_home import verify_sim_home
            for measured in env.unwrapped.agent.robot.get_qpos().detach().cpu().numpy():
                verify_sim_home(measured)
            live.reset(observation)
            return
        env.reset(seed=0, options=dict(reconfigure=True))
        agent = env.unwrapped.agent
        _log_hand_joint_state(env.unwrapped, label="after_env_reset")
        if hand_pose_cfg_path is not None and hand_pose_cfg_path.exists():
            _apply_hand_pose_config_to_agent(agent, hand_pose_cfg_path)
        _log_hand_joint_state(env.unwrapped, label="after_hand_pose_overrides")
        requested_control_mode = startup_cfg.get("requested_control_mode")
        settle_steps = int(startup_cfg.get("settle_steps", 0) or 0)
        gripper_open_signal = startup_cfg.get("gripper_open_signal")
        supported_control_modes = list(getattr(agent, "supported_control_modes", []) or [])
        stabilize_control_mode = _select_startup_stabilize_control_mode(
            supported_control_modes=supported_control_modes,
            requested_control_mode=requested_control_mode,
        )
        if stabilize_control_mode is None:
            if settle_steps > 0:
                raise RuntimeError(
                    "Startup stabilization requires a supported joint-space control mode, "
                    f"but requested control_mode='{requested_control_mode}' and supported={supported_control_modes}."
                )
        elif stabilize_control_mode != requested_control_mode:
            with _temporary_agent_control_mode(env, stabilize_control_mode, reason="startup scene stabilization"):
                _stabilize_env(
                    env,
                    settle_steps,
                    stabilize_control_mode,
                    gripper_hold_signal=gripper_open_signal,
                )
        else:
            _stabilize_env(
                env,
                settle_steps,
                requested_control_mode,
                gripper_hold_signal=gripper_open_signal,
            )
        _sync_controller_targets_to_current_state(env.unwrapped)
        _log_hand_joint_state(env.unwrapped, label="after_reset_and_prepare")
        if mode == "kinematic":
            _set_kinematic_qpos(env, states[0])
        if states is not None:
            expected_initial = states[0] if mode == "kinematic" else env_kwargs["robot_init_qpos"]
            if not np.allclose(_get_robot_qpos(env), expected_initial, atol=1e-6, rtol=0):
                raise RuntimeError("Replay did not start at the resolved initial pose")

    def _try_capture_frame() -> None:
        nonlocal video_capture_failed
        if video_frames is None or video_capture_failed:
            return
        try:
            if viewer_frames is not None and viewer is not None:
                _append_viewer_frame(viewer_frames, viewer)
            video_frames.append(_capture_sensor_video_frame(env, live))
        except Exception as exc:
            # Keep simulation/automatic recordings usable, but never silently
            # publish a manual video with missing frames as a complete recording.
            video_capture_failed = True
            _warn(f"Manual video capture disabled after failure: {type(exc).__name__}: {exc}. Restart viewer to retry.")
            video_frames.close()
            if viewer_frames is not None:
                viewer_frames.close()

    def _reset_replay() -> None:
        nonlocal step_index, autoplay, completed, done_observed, saved_once, video_frames, last_playback_ts, viewer, clipped_steps
        if dataset_recorder is not None:
            dataset_recorder.finish("reset")
        _prepare_startup_state()
        if not (live_mode and args.headless):
            viewer = env.render()
            if viewer is None:
                raise RuntimeError("Viewer re-initialization returned None after reset.")
            scene_axes.attach(viewer)
            if policy_panel is not None:
                policy_panel.attach(viewer)
                _set_live_camera(env, viewer)
            viewer.paused = False
        step_index = 0
        clipped_steps = 0
        autoplay = False
        completed = False
        done_observed = False
        saved_once = False
        if video_frames is not None and not video_capture_failed:
            video_frames.clear()
        if viewer_frames is not None and not video_capture_failed:
            viewer_frames.clear()
        if viewer is not None:
            _refresh_viewer(env, viewer)
        _try_capture_frame()
        last_playback_ts = time.time()
        print("[Replay] Reset to step 0. Press 'n' to autoplay or SPACE to advance one step.")

    def _save_outputs(force: bool = False) -> None:
        nonlocal saved_once
        if saved_once and not force:
            return
        if video_frames is None or video_capture_failed:
            print("[ReplayVideo] Manual capture is disabled; launch with --enable_video_capture to enable V.", flush=True)
            return
        try:
            _save_replay_video_outputs(video_frames, viewer_frames, video_path, gif_path,
                video_fps=video_fps, video_codec=video_codec, video_output_params=video_output_params,
                gif_fps=int(args.gif_fps), gif_scale_width=int(args.gif_scale_width))
            saved_once = True
        except Exception as exc:
            _warn(f"Video export failed; buffers retained for another V attempt: {type(exc).__name__}: {exc}")

    def _advance_one_step(*, log_step_state: bool = False) -> None:
        nonlocal step_index, autoplay, completed, done_observed, clipped_steps
        if completed:
            print("[Replay] Trajectory already finished. Press 'n' to replay from the beginning or 'r' to reset.")
            return
        if step_index >= step_count:
            completed = True
            autoplay = False
            print("[Replay] Trajectory finished.")
            return

        action = live.action(step_index) if live_mode else actions[step_index].astype(np.float32, copy=True)
        if live_mode and action is None:
            if not getattr(live,'controlled_stop',False):raise RuntimeError('Missing live command')
            completed = done_observed = True
            autoplay = False
            live.finish(live.stop_reason)
            return
        if live_mode and viewer is not None and getattr(viewer, 'closed', False):
            autoplay = False
            return  # The window closed while inference was pending; do not step.
        step_index_before = int(step_index)
        if mode == "kinematic":
            before = dataset_recorder.before() if dataset_recorder is not None else None
            _set_kinematic_qpos(env, states[step_index+1])
            terminated = truncated = False
            if dataset_recorder is not None:
                dataset_recorder.after(before, action, kinematic_target=states[step_index+1])
        else:
            step = dataset_recorder.step if dataset_recorder is not None else env.step
            if response is not None:
                result = response.advance(env, action, index=step_index,
                    hold=int(context.payload["hold_ticks"][step_index]), step_fn=step)
            else:
                result = step(action)
            _obs, _reward, terminated, truncated, _info = result
            if states is not None or live_mode:
                clipped_steps += int(env.unwrapped.agent.controller.clipping_flag.any().item())
        step_index += 1
        _refresh_viewer(env, viewer)
        _try_capture_frame()
        if log_step_state:
            _log_manual_step_state(
                env,
                action=action,
                step_index_before=step_index_before,
                step_count=step_count,
            )
        if live_mode and live.cases is not None:
            # Each slot finalizes on its own first terminal step inside LiveRollout.
            if not live.active:
                done_observed = completed = True
                autoplay = False
        elif live_mode and (terminated or truncated):
            done_observed = True
            completed = True
            autoplay = False
            live.finish('success' if bool(_info['success'][0]) else 'terminal_or_horizon')
        if not live_mode and (terminated or truncated) and not done_observed:
            done_observed = True
            _warn(
                f"Environment reported terminated={bool(terminated)} truncated={bool(truncated)} at replay step {step_index}; continuing to the end of the recorded action sequence."
            )
        if step_index >= step_count:
            completed = True
            autoplay = False
            print(f"{progress} Trajectory finished at step {step_index}/{step_count}.")
            if response is not None:
                print(f"[Replay] physics_ticks={response.ticks} gripper_response={response.gripper}")
        elif step_index % 25 == 0:
            print(f"{progress} step {step_index}/{step_count}")

    try:
        video_frames, viewer_frames = _create_video_buffers(args, buffer_root, video_fps,
                                                            video_codec, video_output_params)
        if live_mode:
            if getattr(args,'dagger_protocol',None):
                from openreal2sim.learning.so101.dagger.rollout import DaggerRollout
                live = DaggerRollout(env, args, context)
            else:
                live = LiveRollout(env, args, context)
            dataset_recorder = live
        _prepare_startup_state()
        if not (live_mode and args.headless):
            viewer = env.render()
            if viewer is None:
                raise RuntimeError("Viewer initialization returned None.")
            scene_axes.attach(viewer)
            viewer.paused = False
            if live_mode:
                policy_panel = _LivePolicyPanel(live, args)
                policy_panel.attach(viewer)
                _set_live_camera(env, viewer)
                live.pump = lambda: _refresh_viewer(env, viewer)
        if args.lerobot_output and not live_mode:
            from openreal2sim.learning.so101.dataset_io.recording import InteractiveRecorder
            dataset_recorder = InteractiveRecorder(env, args, kind="replay_" + mode,
                task=context.instruction or "Replay recorded trajectory",
                provenance=dict(config_path=args.config_path, key=context.key,
                    input=getattr(args, "lerobot_import", None) or str(context.npz_path), replay_mode=mode,
                    initial_state=dict(
                        recorded=None if states is None else states[0].tolist(),
                        executed=_get_robot_qpos(env).tolist(),
                        clip_initial_requested=bool(args.clip_initial_to_urdf),
                        clipped=bool(states is not None and not np.allclose(_get_robot_qpos(env), states[0], atol=1e-6, rtol=0)))))
        if viewer is not None:
            _refresh_viewer(env, viewer)
        _try_capture_frame()
        if video_frames is not None:
            print(f"[ReplayVideo] V enabled: streaming sensor video {video_path}; GIF on save: {gif_path}", flush=True)
        else:
            print("[ReplayVideo] V disabled (default); use --enable_video_capture to record manual video/GIF.", flush=True)
        if viewer_frames is not None:
            print("[ReplayVideo] Also records current window view as *__viewer; one frame per simulation step.", flush=True)
        print("Viewer controls:")
        print("- n: autoplay full trajectory")
        print("- SPACE: pause autoplay / advance one step")
        print("- r: reset to step 0")
        if video_frames is not None:
            print("- v: save streamed sensor + window video/GIF immediately")
        print("- F8: show/hide scene axes (X red, Y green, Z blue)")
        print("- F7: axes: world directions at base / base / world origin / both (also available in Scene axes UI)")
        print("- q: quit")
        last_playback_ts = time.time()
        autoplay = bool(getattr(args, "autoplay", False) or (live_mode and args.headless))

        while (live_mode and args.headless) or (viewer is not None and not getattr(viewer, "closed", True)):
            if viewer is not None:
                _refresh_viewer(env, viewer)
            if policy_panel is not None:
                policy_panel.apply_camera_request(env, viewer)
            if policy_panel is not None and policy_panel.apply_requested:
                policy_panel.apply_requested = False
                if policy_panel.apply_settings():
                    _reset_replay()

            if dataset_recorder is not None:
                if _viewer_key_pressed_once(viewer, key_states, "F9"):
                    dataset_recorder.finish("manual_boundary")
                if _viewer_key_pressed_once(viewer, key_states, "F10"):
                    dataset_recorder.finish("discard", discard=True)
            if _viewer_key_pressed_once(viewer, key_states, "F8"):
                scene_axes.visible = not scene_axes.visible
                print(f"[Replay] Scene axes: {'shown' if scene_axes.visible else 'hidden'}")
            if _viewer_key_pressed_once(viewer, key_states, "F7"):
                scene_axes.cycle_frame()
                print(f"[Replay] Axes frame: {scene_axes.frame}")
            if _viewer_key_pressed_once(viewer, key_states, "q"):
                print("[Replay] Quit requested by viewer hotkey.")
                break
            if _viewer_key_pressed_once(viewer, key_states, "r"):
                _reset_replay()
            if _viewer_key_pressed_once(viewer, key_states, "v"):
                _save_outputs(force=True)
            if _viewer_key_pressed_once(viewer, key_states, "n"):
                if completed:
                    _reset_replay()
                autoplay = True
                last_playback_ts = time.time()
                print("[Replay] Autoplay started.")
            if _viewer_key_pressed_once(viewer, key_states, " "):
                if autoplay:
                    autoplay = False
                    print(f"[Replay] Autoplay paused at step {step_index}/{step_count}.")
                else:
                    _advance_one_step(log_step_state=True)

            if autoplay and not completed:
                now = time.time()
                min_dt = 1.0 / max(float(args.playback_fps), 1e-3)
                if (live_mode and args.headless) or now - last_playback_ts >= min_dt:
                    _advance_one_step()
                    last_playback_ts = now

            if completed and (getattr(args, "exit_after_replay", False) or (live_mode and args.headless)):
                break
            if not (live_mode and args.headless):
                time.sleep(0.005)
        if getattr(args, "save_on_exit", False):
            _save_outputs(force=True)
        print(f"[Replay] steps={step_index}, clipped_command_steps={clipped_steps}, final_qpos={_get_robot_qpos(env).tolist()}")
    except BaseException as error:
        if live is not None:
            live.failure = f'{type(error).__name__}: {error}'
        raise
    finally:
        if viewer is not None and not getattr(viewer, "closed", False):
            try:
                viewer.close()
            except Exception:
                pass
        try:
            if dataset_recorder is not None:
                dataset_recorder.close()
        finally:
            if video_frames is not None:
                video_frames.close()
            if viewer_frames is not None:
                viewer_frames.close()
            env.close()

    return 0


def main() -> int:
    args = _parse_args()
    if args.lerobot_root:
        from openreal2sim.learning.so101.dataset_io.client import read_from_args
        args.lerobot_import = read_from_args(args)
        args.npz_path = args.lerobot_import["path"]
        print("[LeRobot] Input:", json.dumps(args.lerobot_import, indent=2))
    context = _load_policy_context(args) if args.policy_socket else _load_replay_context(args)
    return _run_replay(context, args)


if __name__ == "__main__":
    raise SystemExit(main())
