from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict
import yaml
_Y = "\033[33m"
_R = "\033[0m"


def emit_warning(scope: str, message: str) -> None:
    print(f"{_Y}[WARNING] [{scope}] {message}{_R}")


@dataclass(frozen=True)
class SimulationConfigSections:
    config_path: Path
    key: str
    raw_config: Dict[str, Any]
    global_sim: Dict[str, Any]
    local_sim: Dict[str, Any]


@dataclass(frozen=True)
class ResolvedTeleopProfile:
    config_path: Path
    profile_name: str
    sim_delta_remap_rpy_deg: list[float]
    gripper_open_signal: float
    gripper_close_signal: float


@dataclass(frozen=True)
class ResolvedHandContactProfile:
    config_path: Path
    profile_name: str
    profile: Dict[str, Any]
    material_names: list[str]
    link_names: list[str]


@dataclass(frozen=True)
class ResolvedHandControllerProfile:
    config_path: Path
    profile_name: str
    profile: Dict[str, Any]
    summary_fields: Dict[str, Any]


def load_runner_config(config_path: str | Path) -> Dict[str, Any]:
    path = Path(config_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Config file does not exist: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Runner config must be a YAML mapping: {path}")
    return data


def load_simulation_config_sections(config_path: str | Path, key: str) -> SimulationConfigSections:
    data = load_runner_config(config_path)
    keys = data.get("keys", [])
    local = data.get("local", {})
    global_sim = ((data.get("global") or {}).get("simulation") or {})
    if not key:
        raise ValueError("RC5 unified bootstrap requires an explicit config key.")
    if key not in local:
        available = ", ".join(sorted(local.keys()))
        raise KeyError(f"Config key '{key}' not found. Available keys: {available}")
    if keys and key not in keys:
        raise ValueError(f"Config key '{key}' exists in local but is not declared under top-level keys.")

    local_sim = ((local.get(key) or {}).get("simulation") or {})
    if not isinstance(local_sim, dict):
        raise ValueError(f"local.{key}.simulation must be a mapping")

    return SimulationConfigSections(
        config_path=Path(config_path).expanduser().resolve(),
        key=key,
        raw_config=data,
        global_sim=global_sim,
        local_sim=local_sim,
    )


def pick_simulation_value(
    sections: SimulationConfigSections,
    name: str,
    default: Any = None,
    *,
    cli_value: Any = None,
) -> Any:
    if cli_value is not None:
        return cli_value
    if name in sections.local_sim:
        return sections.local_sim[name]
    if name in sections.global_sim:
        return sections.global_sim[name]
    return default


def resolve_local_config_path(path_str: str | Path) -> Path:
    path = Path(path_str)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path


def load_teleop_profile_config(teleop_profile_config: str | Path) -> tuple[Path, Dict[str, Any]]:
    cfg_path = resolve_local_config_path(teleop_profile_config)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Teleop profile config not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    profiles = cfg.get("profiles")
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError(f"Teleop profile config must define non-empty 'profiles': {cfg_path}")
    return cfg_path, cfg


def load_hand_contact_config(hand_contact_config: str | Path) -> tuple[Path, Dict[str, Any]]:
    cfg_path = resolve_local_config_path(hand_contact_config)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Hand contact config not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    profiles = cfg.get("profiles")
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError(f"Hand contact config must define non-empty 'profiles': {cfg_path}")
    return cfg_path, cfg


def load_hand_controller_config(hand_controller_config: str | Path) -> tuple[Path, Dict[str, Any]]:
    cfg_path = resolve_local_config_path(hand_controller_config)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Hand controller config not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    profiles = cfg.get("profiles")
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError(f"Hand controller config must define non-empty 'profiles': {cfg_path}")
    return cfg_path, cfg


def resolve_teleop_profile(
    teleop_profile_config: str | Path,
    teleop_profile: str,
) -> ResolvedTeleopProfile:
    cfg_path, cfg = load_teleop_profile_config(teleop_profile_config)
    profiles = cfg["profiles"]
    if teleop_profile not in profiles:
        raise KeyError(
            f"Teleop profile '{teleop_profile}' not found in {cfg_path}. "
            f"Available profiles: {', '.join(sorted(profiles.keys()))}"
        )
    profile = profiles[teleop_profile]
    remap = profile.get("sim_delta_remap_rpy_deg")
    open_signal = profile.get("gripper_open_signal")
    close_signal = profile.get("gripper_close_signal")
    if remap is None:
        raise ValueError(
            f"Teleop profile '{teleop_profile}' in {cfg_path} must define sim_delta_remap_rpy_deg"
        )
    if len(remap) != 3:
        raise ValueError(
            f"Teleop profile '{teleop_profile}' in {cfg_path} must define exactly 3 values for "
            f"sim_delta_remap_rpy_deg, got {len(remap)}"
        )
    if open_signal is None or close_signal is None:
        raise ValueError(
            f"Teleop profile '{teleop_profile}' in {cfg_path} must define both "
            f"gripper_open_signal and gripper_close_signal"
        )
    return ResolvedTeleopProfile(
        config_path=cfg_path,
        profile_name=teleop_profile,
        sim_delta_remap_rpy_deg=[float(x) for x in remap],
        gripper_open_signal=float(open_signal),
        gripper_close_signal=float(close_signal),
    )


def apply_teleop_profile_overrides(
    config_overrides: Dict[str, Any],
    *,
    scope: str = "Teleop",
) -> ResolvedTeleopProfile | None:
    profile_name = config_overrides.get("teleop_profile")
    profile_cfg_path = config_overrides.get("teleop_profile_config")
    if profile_name is None and profile_cfg_path is None:
        return None
    if profile_name is None:
        raise ValueError("teleop_profile_config was provided but teleop_profile is missing")
    if profile_cfg_path is None:
        raise ValueError("teleop_profile was provided but teleop_profile_config is missing")

    resolved = resolve_teleop_profile(profile_cfg_path, profile_name)
    config_overrides["teleop_profile_config"] = str(resolved.config_path)
    config_overrides["teleop_profile"] = resolved.profile_name
    config_overrides["sim_delta_remap_rpy_deg"] = list(resolved.sim_delta_remap_rpy_deg)
    config_overrides["gripper_open_signal"] = float(resolved.gripper_open_signal)
    config_overrides["gripper_close_signal"] = float(resolved.gripper_close_signal)
    print(
        f"[{scope}] Loaded profile '{resolved.profile_name}' from {resolved.config_path}: "
        f"sim_delta_remap_rpy_deg={config_overrides['sim_delta_remap_rpy_deg']}, "
        f"gripper_open_signal={config_overrides['gripper_open_signal']:+.3f}, "
        f"gripper_close_signal={config_overrides['gripper_close_signal']:+.3f}"
    )
    return resolved


def resolve_hand_contact_profile(
    hand_contact_config: str | Path,
    hand_contact_profile: str,
) -> ResolvedHandContactProfile:
    cfg_path, cfg = load_hand_contact_config(hand_contact_config)
    profiles = cfg["profiles"]
    if hand_contact_profile not in profiles:
        raise KeyError(
            f"Hand contact profile '{hand_contact_profile}' not found in {cfg_path}. "
            f"Available profiles: {', '.join(sorted(profiles.keys()))}"
        )
    profile = profiles[hand_contact_profile]
    materials_cfg = profile.get("materials", profile.get("_materials"))
    links_cfg = profile.get("links", profile.get("link"))
    if not isinstance(materials_cfg, dict) or not materials_cfg:
        raise ValueError(
            f"Hand contact profile '{hand_contact_profile}' in {cfg_path} must define non-empty "
            f"'materials' (or '_materials')"
        )
    if not isinstance(links_cfg, dict) or not links_cfg:
        raise ValueError(
            f"Hand contact profile '{hand_contact_profile}' in {cfg_path} must define non-empty "
            f"'links' (or 'link')"
        )
    return ResolvedHandContactProfile(
        config_path=cfg_path,
        profile_name=hand_contact_profile,
        profile=dict(profile),
        material_names=sorted(materials_cfg.keys()),
        link_names=sorted(links_cfg.keys()),
    )


def apply_hand_contact_profile_overrides(
    config_overrides: Dict[str, Any],
    *,
    scope: str = "HandContact",
) -> ResolvedHandContactProfile | None:
    profile_name = config_overrides.get("hand_contact_profile")
    profile_cfg_path = config_overrides.get("hand_contact_config")
    if profile_name is None and profile_cfg_path is None:
        return None
    if profile_name is None:
        raise ValueError("hand_contact_config was provided but hand_contact_profile is missing")
    if profile_cfg_path is None:
        raise ValueError("hand_contact_profile was provided but hand_contact_config is missing")

    resolved = resolve_hand_contact_profile(profile_cfg_path, profile_name)
    config_overrides["hand_contact_config"] = str(resolved.config_path)
    config_overrides["hand_contact_profile"] = resolved.profile_name
    config_overrides["hand_contact"] = dict(resolved.profile)
    print(
        f"[{scope}] Loaded profile '{resolved.profile_name}' from {resolved.config_path}: "
        f"materials={resolved.material_names}, links={resolved.link_names}"
    )
    return resolved


def resolve_hand_controller_profile(
    hand_controller_config: str | Path,
    hand_controller_profile: str,
) -> ResolvedHandControllerProfile:
    cfg_path, cfg = load_hand_controller_config(hand_controller_config)
    profiles = cfg["profiles"]
    if hand_controller_profile not in profiles:
        raise KeyError(
            f"Hand controller profile '{hand_controller_profile}' not found in {cfg_path}. "
            f"Available profiles: {', '.join(sorted(profiles.keys()))}"
        )
    profile = profiles[hand_controller_profile]
    if not isinstance(profile, dict):
        raise ValueError(f"Hand controller profile '{hand_controller_profile}' in {cfg_path} must be a mapping")
    summary_fields = {
        k: profile[k] for k in ("stiffness", "damping", "force_limit", "friction") if k in profile
    }
    if not summary_fields:
        raise ValueError(
            f"Hand controller profile '{hand_controller_profile}' in {cfg_path} must define at least one of "
            f"stiffness/damping/force_limit/friction"
        )
    return ResolvedHandControllerProfile(
        config_path=cfg_path,
        profile_name=hand_controller_profile,
        profile=dict(profile),
        summary_fields=summary_fields,
    )


def apply_hand_controller_profile_overrides(
    config_overrides: Dict[str, Any],
    *,
    scope: str = "HandController",
) -> ResolvedHandControllerProfile | None:
    profile_name = config_overrides.get("hand_controller_profile")
    profile_cfg_path = config_overrides.get("hand_controller_config")
    if profile_name is None and profile_cfg_path is None:
        return None
    if profile_name is None:
        raise ValueError("hand_controller_config was provided but hand_controller_profile is missing")
    if profile_cfg_path is None:
        raise ValueError("hand_controller_profile was provided but hand_controller_config is missing")

    resolved = resolve_hand_controller_profile(profile_cfg_path, profile_name)
    config_overrides["hand_controller_config"] = str(resolved.config_path)
    config_overrides["hand_controller_profile"] = resolved.profile_name
    config_overrides["hand_controller"] = dict(resolved.profile)
    summary = ", ".join(f"{k}={v}" for k, v in resolved.summary_fields.items())
    print(f"[{scope}] Loaded profile '{resolved.profile_name}' from {resolved.config_path}: {summary}")
    return resolved
