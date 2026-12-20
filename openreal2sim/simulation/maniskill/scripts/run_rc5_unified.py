from __future__ import annotations
import argparse
import sys
from typing import Optional, Sequence
from openreal2sim.simulation.maniskill.scripts.rc5_unified_tasks import SUPPORTED_TASK_TYPES
_LEGACY_HELP = argparse.SUPPRESS
_VALID_RUN_MODES = ("episode", "collection")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SO101 planner runner."
    )
    parser.add_argument(
        "--run_mode",
        default="episode",
        metavar="MODE",
        help='episode: current config placement; collection: manifest or seeded variants.',
    )
    parser.add_argument(
        "--motion_backend",
        required=False,
        default=None,
        metavar="BACKEND",
        help=(
            "Motion backend: so101_mplib for SO101 (auto-selected by robot_uids). "
            "If omitted, local.<key>.simulation.unified_planner_backend is used."
        ),
    )
    parser.add_argument(
        "--task_type",
        default="pick_up",
        metavar="TASK_TYPE",
        help=(
            "SO101: pick_up or pick_and_place (default)."
        ),
    )
    parser.add_argument(
        "--task_object_id",
        default=None,
        help="Optional explicit task object id for the unified task layer.",
    )
    parser.add_argument(
        "--task_destination_id",
        default=None,
        help=_LEGACY_HELP,
    )
    parser.add_argument(
        "--task_prompt",
        default=None,
        help="Optional natural-language task prompt stored in the unified task layer.",
    )
    parser.add_argument(
        "--config_path",
        default="configs/scenes/s569.yaml",
        help="Runner config used as the source of key/bootstrap/object placement defaults.",
    )
    parser.add_argument(
        "--key",
        default=None,
        help="SO101 scene key in local.",
    )
    parser.add_argument(
        "--scene",
        default=None,
        help="Scene path forwarded to the runtime.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        default=False,
        help="Run without a viewer.",
    )
    parser.add_argument(
        "--num_envs",
        type=int,
        default=1,
        help="Requested runtime batch size.",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help='SO101 run directory (must be new).',
    )
    parser.add_argument(
        "--collection_manifest",
        default=None,
        help='Placement manifest: explicit episodes or grid Cartesian product (X/Y/yaw/scale).',
    )
    parser.add_argument(
        "--placement_manifest",
        default=None,
        help='Alias of collection_manifest.',
    )
    parser.add_argument(
        "--placement_seed_start",
        type=int,
        default=None,
        help='First deterministic seed for random XY collection.',
    )
    parser.add_argument(
        "--num_episodes",
        type=int,
        default=None,
        help='Number of random placement attempts.',
    )
    parser.add_argument(
        "--seed_position_jitter_xy",
        type=float,
        default=0.05,
        help='Random XY half-range in metres around configured position.',
    )
    parser.add_argument(
        "--runtime_sim_patch",
        default=None,
        help=_LEGACY_HELP,
    )
    from openreal2sim.learning.so101.dataset_io.client import add_arguments
    add_arguments(parser, read=False)
    parser.add_argument("--planning_workers", type=int, default=8, help="SO101: independent CPU planning workers; physics uses a synchronous GPU barrier.")
    parser.add_argument("--gripper-response", choices=("ideal","lelab"),
                        help="SO101 jaw drive. Direct laboratory planning retains its original PD defaults.")
    parser.add_argument("--planning_timeout", type=float, default=5., help="SO101: maximum seconds per planning request.")
    parser.add_argument("--dry_run", action="store_true", help="SO101: materialize collection/configs without simulation.")
    parser.add_argument("--so101_raw_rgb", action="store_true", help="Retain lossless native RGB camera pairs without a dataset worker.")
    parser.add_argument("--so101_recovery_home", nargs=6, type=float, help="Plan a recovery from the initial pose to this original HOME in radians.")
    parser.add_argument("--no_lerobot", action="store_true", help="SO101: retain diagnostic artifacts only, without dataset export.")
    return parser


def _validate_parser_surface_args(args: argparse.Namespace) -> None:
    if str(args.run_mode) not in _VALID_RUN_MODES:
        supported = ", ".join(_VALID_RUN_MODES)
        raise ValueError(f"Unsupported run_mode: {args.run_mode!r}. Supported values: {supported}.")
    if args.motion_backend is not None and str(args.motion_backend) != "so101_mplib":
        supported = "so101_mplib"
        raise ValueError(
            f"Unsupported motion_backend: {args.motion_backend!r}. Supported values: {supported}."
        )
    if str(args.task_type) not in SUPPORTED_TASK_TYPES:
        supported = ", ".join(SUPPORTED_TASK_TYPES)
        raise ValueError(
            f"Unsupported task_type: {args.task_type!r}. Supported values: {supported}."
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    effective_argv = list(sys.argv[1:] if argv is None else argv)
    args, _unknown = parser.parse_known_args(effective_argv)
    _validate_parser_surface_args(args)
    from openreal2sim.simulation.maniskill.scripts.rc5_unified_so101 import uses_so101, run_so101
    if uses_so101(args):
        return run_so101(args, effective_argv, _unknown)
    raise ValueError("so101_mplib requires robot_uids=so101_openr2s in the selected config key")


if __name__ == "__main__":
    raise SystemExit(main())
