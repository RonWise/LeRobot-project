from __future__ import annotations
import argparse
import copy
import itertools
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping
import numpy as np
from openreal2sim.simulation.maniskill.scripts.rc5_unified_bootstrap import emit_warning, load_runner_config, load_simulation_config_sections, pick_simulation_value


@dataclass(frozen=True)
class EpisodePlacementSpec:
    episode_id: str
    episode_index: int
    object_id: str
    task_semantic_name: str
    placement_source: str
    placement_seed: int | None
    placement: Dict[str, Any]
    object_placements_override: Dict[str, Dict[str, Any]] | None = None


@dataclass(frozen=True)
class CollectionRequest:
    motion_backend: str
    task_type: str
    config_path: Path
    key: str
    scene_path: str
    output_dir: Path
    num_envs: int
    headless: bool
    task_object_id: str
    task_semantic_name: str
    dense_episode_image_width: int
    dense_episode_image_height: int
    save_dense_episode_artifact: bool
    save_debug_video: bool
    save_debug_gif: bool
    save_object_pose_trace: bool
    embed_runtime_bundle_in_rl4vla_raw_npz: bool
    rl4vla_success_output_dir: Path | None
    rl4vla_success_index_start: int
    runtime_sim_patch_path: Path | None
    passthrough_argv: List[str]
    episodes: tuple[EpisodePlacementSpec, ...]


def _load_manifest(path_str: str | Path) -> List[Dict[str, Any]]:
    path = Path(path_str).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Placement manifest does not exist: {path}")
    data = load_runner_config(path)
    if "grid" in data:
        if "episodes" in data:
            raise ValueError("Manifest must use either episodes or grid, not both")
        grid = _require_mapping(data["grid"], label="grid")
        unknown = set(grid) - {"x", "y", "z", "yaw_degrees", "scale"}
        if unknown or not {"x", "y", "yaw_degrees"} <= set(grid):
            raise ValueError("grid requires x, y, yaw_degrees; optional z, scale")
        axes = [grid.get(k, default) for k, default in
                [("x", None), ("y", None), ("z", [0.]), ("yaw_degrees", None), ("scale", [None])]]
        for axis in axes:
            if not isinstance(axis, list) or not axis:
                raise ValueError("Each grid axis must be a nonempty list")
            if any(v is not None and not math.isfinite(float(v)) for v in axis):
                raise ValueError("Grid values must be finite")
        if math.prod(map(len, axes)) > 100000:
            raise ValueError("Grid exceeds 100000 episodes; split into manifests")
        template = _require_mapping(data.get("base_episode", {}), label="base_episode")
        episodes = []
        for x, y, z, yaw, scale in itertools.product(*axes):
            item = copy.deepcopy(template)
            placement = item.setdefault("placement", {})
            a = math.radians(float(yaw)) / 2
            placement.update(position=[float(x), float(y), float(z)], orientation=[math.cos(a), 0., 0., math.sin(a)])
            if scale is not None:
                if float(scale) <= 0:
                    raise ValueError("Grid scale must be positive")
                placement["scale"] = float(scale)
            episodes.append(item)
        return episodes
    if "episodes" not in data:
        raise ValueError(f"Placement manifest must define a top-level 'episodes' list: {path}")
    episodes = data["episodes"]
    if not isinstance(episodes, list) or not episodes:
        raise ValueError(f"Placement manifest 'episodes' must be a non-empty list: {path}")
    normalized: List[Dict[str, Any]] = []
    for idx, item in enumerate(episodes):
        if not isinstance(item, dict):
            raise ValueError(f"Placement manifest episode #{idx} must be a mapping: {path}")
        normalized.append(dict(item))
    return normalized


def _require_mapping(value: Any, *, label: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return dict(value)


def _require_position_triplet(value: Any, *, label: str) -> List[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{label} must define exactly 3 numeric values")
    return [float(item) for item in value]


def _require_orientation_quat(value: Any, *, label: str) -> List[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{label} must define exactly 4 numeric values in wxyz order")
    return [float(item) for item in value]


def _resolve_task_semantic_name_from_object_cfg(
    object_cfg: Mapping[str, Any],
    *,
    object_id: str,
) -> str:
    semantic_name = object_cfg.get("task_semantic_name")
    if isinstance(semantic_name, str) and semantic_name.strip():
        return str(semantic_name).strip()
    display_name = object_cfg.get("name")
    if isinstance(display_name, str) and display_name.strip():
        emit_warning(
            "RC5Collection",
            "Missing task_semantic_name for object "
            f"{object_id}; falling back to object name '{str(display_name).strip().replace('_', ' ')}'.",
        )
        return str(display_name).strip().replace("_", " ")
    emit_warning(
        "RC5Collection",
        f"Missing task_semantic_name and name for object {object_id}; falling back to technical object id.",
    )
    return str(object_id)


@lru_cache(maxsize=32)
def _load_object_placements_for_config(config_path: str, key: str) -> Mapping[str, Any]:
    sections = load_simulation_config_sections(config_path, key)
    object_placements = pick_simulation_value(sections, "object_placements", None)
    if not isinstance(object_placements, dict) or not object_placements:
        raise ValueError(
            f"Collector requires object_placements in config for key '{key}' to resolve base placements."
        )
    return object_placements


def _resolve_base_object_placement(
    config_path: str | Path,
    key: str,
    object_id: str,
) -> Dict[str, Any]:
    config_path_str = str(Path(config_path).expanduser().resolve())
    object_placements = _load_object_placements_for_config(config_path_str, key)
    if object_id not in object_placements:
        available = ", ".join(sorted(object_placements.keys()))
        raise KeyError(
            f"Object placement for '{object_id}' not found under key '{key}'. Available objects: {available}"
        )
    base_cfg = _require_mapping(
        object_placements[object_id],
        label=f"object_placements.{object_id}",
    )
    base_cfg["position"] = _require_position_triplet(
        base_cfg.get("position"),
        label=f"object_placements.{object_id}.position",
    )
    orientation = base_cfg.get("orientation", [1.0, 0.0, 0.0, 0.0])
    base_cfg["orientation"] = _require_orientation_quat(
        orientation,
        label=f"object_placements.{object_id}.orientation",
    )
    return base_cfg


def _build_seeded_placement(
    base_cfg: Mapping[str, Any],
    *,
    seed: int,
    jitter_xy: float,
) -> Dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    base_position = _require_position_triplet(base_cfg.get("position"), label="base position")
    dx = float(rng.uniform(-jitter_xy, jitter_xy))
    dy = float(rng.uniform(-jitter_xy, jitter_xy))
    placement = dict(base_cfg)
    # A fixed episode must use exactly the same spawn as live inference.
    # Preserve the historical rounding of randomized proposals only.
    placement["position"] = base_position if jitter_xy == 0 else [
        round(base_position[0] + dx, 6),
        round(base_position[1] + dy, 6),
        round(base_position[2], 6),
    ]
    placement["orientation"] = _require_orientation_quat(
        placement.get("orientation"),
        label="base orientation",
    )
    return placement


def _merge_manifest_episode_placement(
    base_cfg: Mapping[str, Any],
    episode_cfg: Mapping[str, Any],
) -> Dict[str, Any]:
    explicit = _require_mapping(
        episode_cfg.get("placement"),
        label="manifest episode placement",
    )
    merged = dict(base_cfg)
    merged.update(explicit)
    merged["position"] = _require_position_triplet(
        merged.get("position"),
        label="manifest episode placement.position",
    )
    merged["orientation"] = _require_orientation_quat(
        merged.get("orientation", [1.0, 0.0, 0.0, 0.0]),
        label="manifest episode placement.orientation",
    )
    return merged


def _resolve_manifest_object_placements_override(
    config_path: str | Path,
    key: str,
    episode_cfg: Mapping[str, Any],
) -> Dict[str, Dict[str, Any]] | None:
    raw_override = episode_cfg.get("object_placements_override")
    if raw_override is None:
        return None
    override_mapping = _require_mapping(
        raw_override,
        label="manifest episode object_placements_override",
    )
    resolved: Dict[str, Dict[str, Any]] = {}
    for object_id, object_cfg in override_mapping.items():
        if not isinstance(object_id, str) or not object_id.strip():
            raise ValueError("manifest episode object_placements_override keys must be non-empty strings")
        base_cfg = _resolve_base_object_placement(config_path, key, object_id)
        explicit_cfg = _require_mapping(
            object_cfg,
            label=f"manifest episode object_placements_override.{object_id}",
        )
        merged = dict(base_cfg)
        merged.update(explicit_cfg)
        merged["position"] = _require_position_triplet(
            merged.get("position"),
            label=f"manifest episode object_placements_override.{object_id}.position",
        )
        merged["orientation"] = _require_orientation_quat(
            merged.get("orientation", [1.0, 0.0, 0.0, 0.0]),
            label=f"manifest episode object_placements_override.{object_id}.orientation",
        )
        resolved[object_id] = merged
    return resolved


def _resolve_episode_specs(
    args: argparse.Namespace,
    *,
    config_path: Path,
    key: str,
    task_object_id: str,
) -> tuple[EpisodePlacementSpec, ...]:
    if args.placement_manifest and args.placement_seed_start is not None:
        raise ValueError(
            "Choose exactly one placement source: --placement_manifest or "
            "--placement_seed_start/--num_episodes."
        )

    base_object_cfg = _resolve_base_object_placement(config_path, key, task_object_id)

    if args.placement_manifest:
        manifest_episodes = _load_manifest(args.placement_manifest)
        resolved = []
        for idx, item in enumerate(manifest_episodes):
            object_id = str(item.get("object_id", task_object_id))
            episode_base_object_cfg = _resolve_base_object_placement(config_path, key, object_id)
            object_placements_override = _resolve_manifest_object_placements_override(
                config_path,
                key,
                item,
            )
            placement = _merge_manifest_episode_placement(episode_base_object_cfg, item)
            if object_placements_override is not None:
                merged_target_override = dict(placement)
                merged_target_override.update(object_placements_override.get(object_id) or {})
                object_placements_override[object_id] = merged_target_override
            resolved.append(
                EpisodePlacementSpec(
                    episode_id=f"episode_{idx:06d}",
                    episode_index=idx,
                    object_id=object_id,
                    task_semantic_name=_resolve_task_semantic_name_from_object_cfg(
                        episode_base_object_cfg,
                        object_id=object_id,
                    ),
                    placement_source="manifest",
                    placement_seed=int(item["placement_seed"]) if "placement_seed" in item else None,
                    placement=placement,
                    object_placements_override=object_placements_override,
                )
            )
        return tuple(resolved)

    if args.placement_seed_start is None:
        raise ValueError(
            "Collector V0 requires a placement source. Provide --placement_manifest or "
            "--placement_seed_start together with --num_episodes."
        )
    if args.num_episodes is None:
        raise ValueError("--num_episodes is required when --placement_seed_start is used.")
    if args.num_episodes <= 0:
        raise ValueError("--num_episodes must be >= 1")
    if args.seed_position_jitter_xy < 0:
        raise ValueError("--seed_position_jitter_xy must be >= 0")

    episodes = []
    for idx in range(int(args.num_episodes)):
        seed = int(args.placement_seed_start) + idx
        episodes.append(
            EpisodePlacementSpec(
                episode_id=f"episode_{idx:06d}",
                episode_index=idx,
                object_id=task_object_id,
                task_semantic_name=_resolve_task_semantic_name_from_object_cfg(
                    base_object_cfg,
                    object_id=task_object_id,
                ),
                placement_source="seeded_fixed",
                placement_seed=seed,
                placement=_build_seeded_placement(
                    base_object_cfg,
                    seed=seed,
                    jitter_xy=float(args.seed_position_jitter_xy),
                ),
                object_placements_override=None,
            )
        )
    return tuple(episodes)


def _clone_runtime_config_with_episode_placement(
    request: CollectionRequest,
    episode: EpisodePlacementSpec,
    *, source=None,
) -> Dict[str, Any]:
    raw_config = source if source is not None else load_runner_config(request.config_path)
    local = raw_config.get("local")
    if not isinstance(local, dict) or request.key not in local:
        raise ValueError(
            f"Runtime config materialization requires local.{request.key} in {request.config_path}."
        )
    local_key_cfg = local[request.key]
    if not isinstance(local_key_cfg, dict):
        raise ValueError(f"local.{request.key} must be a mapping in {request.config_path}")
    simulation = local_key_cfg.get("simulation")
    if not isinstance(simulation, dict):
        raise ValueError(f"local.{request.key}.simulation must be a mapping in {request.config_path}")

    runtime_config = copy.deepcopy(raw_config)
    runtime_sim = runtime_config["local"][request.key]["simulation"]
    runtime_object_placements = dict(runtime_sim.get("object_placements") or {})
    if episode.object_placements_override is not None:
        for object_id, object_cfg in episode.object_placements_override.items():
            runtime_object_placements[object_id] = dict(object_cfg)
    else:
        runtime_object_placements[episode.object_id] = dict(episode.placement)
    runtime_sim["placement_mode"] = "fixed"
    runtime_sim["manip_object_id"] = episode.object_id
    runtime_sim["object_placements"] = runtime_object_placements
    if request.runtime_sim_patch_path is not None:
        _apply_runtime_sim_patch(
            runtime_sim,
            patch_path=request.runtime_sim_patch_path,
        )
    return runtime_config


def _load_runtime_sim_patch(path: Path) -> Dict[str, Any]:
    patch_path = Path(path).expanduser().resolve()
    if not patch_path.exists():
        raise FileNotFoundError(f"Runtime sim patch does not exist: {patch_path}")
    payload = load_runner_config(patch_path)
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"Runtime sim patch must be a non-empty mapping: {patch_path}")
    return dict(payload)


def _deep_merge_mapping(base: Dict[str, Any], patch: Mapping[str, Any], *, label: str) -> Dict[str, Any]:
    for key, value in patch.items():
        if isinstance(value, Mapping):
            existing = base.get(key)
            if existing is None:
                base[key] = dict(value)
                continue
            if not isinstance(existing, dict):
                raise ValueError(f"{label}.{key} cannot merge mapping into non-mapping value")
            _deep_merge_mapping(existing, value, label=f"{label}.{key}")
            continue
        base[key] = value
    return base


def _apply_runtime_sim_patch(runtime_sim: Dict[str, Any], *, patch_path: Path) -> None:
    patch_payload = _load_runtime_sim_patch(patch_path)
    _deep_merge_mapping(runtime_sim, patch_payload, label="runtime_sim_patch")
