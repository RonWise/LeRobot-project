"""Supervised Day 3 SmolVLA with a measured, routed return before inference."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import gc
import json
import os
from pathlib import Path
import signal
import sys

import cv2
import numpy as np
import yaml

from openreal2sim.learning.so101.lab_deployment import cli, core, runtime
from openreal2sim.learning.so101.tcp_contract import URDFKinematics
from . import day3_mplib as d3, pick
from .pick_home import ACCEPTED_HOME, RESIDUAL_STATES, Alignment, add_relaxed_option

ROOT = d3.ROOT


def approach_config(c, start, p):
    """Allow the same empty-gripper following error as S only while closing."""
    motion = c["home_motion"]
    arm, grip = motion["max_tracking_error"]
    if start[5] > p["home_target_native"][5]:
        grip = max(grip, min(2., c["home_gripper_tolerance_percent"]))
    return dict(c, home_motion=dict(motion, max_tracking_error=[arm, grip]),
                empty_gripper_trim=bool(start[5] > p["home_target_native"][5]))


def prepare(session, cap, folder, p, c, b, marks=None, home_only=False, relaxed=False):
    """No motor I/O. The measured pose may be far from HOME."""
    q = d3.measured_capture(cap, p, c, b)
    if core.read(cap / "context.json")["config_sha256"] != core.digest(session / "config.json"):
        raise ValueError("Snapshot and session differ")
    if marks is None:
        marks = pick.register(cap, session, p, False)
    frame = cv2.imread(str(cap / "front_latest.png"))
    camera = pick.vision.calibrate(core.read(d3.INTRINSICS), pick.day2_scene.BASE,
                                   d3.rebase(marks["pairs"], p))
    objects = pick.vision.detect(camera, frame, home_only=home_only)
    core.write(folder / "objects.json", objects)
    core.write(folder / "marks.json", marks)
    alignment = Alignment(None, p, approach_config(c, q, p), b, q, before=True,
                          routed_cube_xy_m=objects["blue_cube"]["xy"], allow_pick_residual=True, relaxed=relaxed)
    preview = alignment.preview()
    preview["max_tracking_error"] = alignment.c["home_motion"]["max_tracking_error"]
    core.write(folder / "home_preview.json", preview)
    print("Допуск слежения при подводе, ° и п. п.", preview["max_tracking_error"])
    if relaxed:
        print("--relaxed · допуск стабильной HOME, ° и п. п.", preview["acceptance_native"])
    print("До HOME S, пять углов в градусах и раскрытие в п. п.", np.round(alignment.target-q, 2))
    print("Номинальное время, с", preview["nominal_steps"]/c["fps"],
          "· смещение центра губок, мм", np.round(preview["clearance"]["tip_midpoint_delta_mm"], 1))
    print("Минимальные расчётные зазоры, мм",
          {k: round(v, 1) for k, v in preview["clearance"].items() if k.endswith("_mm") and np.isscalar(v)})

    def verify(obs, name):
        def compare(view):
            current = cv2.cvtColor(view["front"], cv2.COLOR_RGB2BGR)
            pick.vision.require_fresh(objects, pick.vision.detect(camera, current, home_only=home_only))
        pick.verify_layout(obs, b.vector(obs), p, compare, frame, marks["pairs"], folder, name+".json",
                           home_only=home_only)

    return alignment, verify


def verify_pose(robot, c, b, optics, verify, name, alignment, *, at_home):
    if not robot.is_calibrated:
        raise ValueError("Изменилась калибровка приводов")
    controls = optics.check_controls()
    obs, _ = runtime.camera_observation(robot, c)
    q = b.vector(obs)
    verify(obs, name)
    if at_home:
        alignment.check_start(q, alignment.nominal, name)
        core.require_home(b, q, c)
        core.training_home(b, q, c, cli.start_profile(ROOT, "S"), enforce=True)
        for reg, expected in (("Torque_Enable", 1), ("Operating_Mode", 0), ("Lock", 1),
                              ("Goal_Position", alignment.aim)):
            values = robot.bus.sync_read(reg, normalize=False)
            if set(values) != set(b.names) or not np.all(np.array([values[k] for k in b.names]) == expected):
                raise ValueError(f"HOME не подтверждена приводами. Проверьте {reg}")
    else:
        core.require_settled_home(core.home_error(q, alignment.last, c), name)
    return q, controls


def check_preview(out, b, q, k=20):
    stats = core.read(out / "status.json")
    if (stats["physical_commands_enabled"] or stats["status"] != "TIME_LIMIT_REACHED"
            or stats.get("action_steps") != k or stats["frames"] < k or stats["recording_error"]):
        raise ValueError(f"Нет проверенного первого блока из {k} команд")
    with (out / "telemetry.jsonl").open() as f:
        frames = [row for row in map(json.loads, f) if row["event"] == "frame"][:k]
    if len(frames) != k or any(row["sent_action"] is not None for row in frames):
        raise ValueError("Неполная проверка модели без движения")
    kin = URDFKinematics(ROOT / "assets/robots/so101/so101.urdf")
    goals = np.stack([q] + [b.vector(row["dry_target"]) for row in frames])
    tips = kin.midpoint(b.model(goals))*1000
    print(f"Прогноз первых {k} команд, смещение XYZ, мм", np.round(tips[-1]-tips[0], 1))
    print("Первый шаг, ° и п. п.", np.round(goals[1]-goals[0], 2))
    print("Целей с ограничением в первом блоке", sum(bool(row["policy_clipped"]) for row in frames))


def checkpoint_entry(name, settings):
    """Prefer the signed-off lab file list, then the training run's file hashes."""
    manifest = ROOT / "configs/robot/models.json"
    known = core.read(manifest)["models"]
    sources = [manifest]
    # The robot manifest is part of the qualified HOME profile.
    # Only the release settings select deployment weights.
    settings = ROOT / settings
    sources.append(settings)
    aliases = yaml.safe_load(settings.read_text())["models"]
    if name not in aliases:
        raise ValueError(f"Unknown model {name!r}. Choose one of {list(aliases)}")
    path = ROOT / aliases[name]
    if not (path/"model.safetensors").is_file():
        raise ValueError(f"Unknown or incomplete local checkpoint {name!r} ({path})")
    marker = path.parent/"training_state/so101_resume.json"
    required = known["S"]["files"]
    if marker.is_file():
        sources.append(marker)
        hashes = core.read(marker)["files"]
        try:
            files = {f: {"sha256": hashes["pretrained_model/"+f]} for f in required}
        except KeyError as exc:
            raise ValueError(f"Incomplete checkpoint manifest {marker}: {exc}") from exc
    else:
        # A standalone export has no training state. Record its identity before loading.
        print("Отдельный checkpoint без манифеста обучения. Фиксирую SHA-256 локальных файлов.")
        files = {f: {"sha256": core.digest(path/f)} for f in required}
    return dict(checkpoint=str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path), files=files), sources


class SPolicy:
    """Keep weights and processors for this invocation only, never the action queue."""

    def __init__(self, name="S_dense500_90k", action_steps=20, settings=Path("configs/inference.yaml")):
        self.name = name
        self.action_steps = runtime.check_action_steps(action_steps)
        self.settings = settings
        self.entry = None
        self.loaded = None
        self.identity = None

    def check(self, task):
        # load_model checks the SHA-256 of every file on first use. Pin the
        # manifest and file identities without streaming the weights again.
        if self.entry is None:
            self.entry, self.sources = checkpoint_entry(self.name, self.settings)
        checkpoint = ROOT / self.entry["checkpoint"]
        files = [(s.st_dev, s.st_ino, s.st_size, s.st_ctime_ns)
                 for s in ((checkpoint / name).stat() for name in self.entry["files"])]
        identity = (task, self.name, self.action_steps, [core.digest(p) for p in self.sources], files)
        if self.identity is not None and identity != self.identity:
            raise ValueError("Задача, K или файлы модели изменились. Запустите новую серию.")
        return identity

    def metadata(self):
        return dict(protocol="day3_vla", model=self.name, checkpoint=self.entry["checkpoint"],
                    checkpoint_files=self.entry["files"], action_steps=self.action_steps, chunk_size=50)

    def get(self, task):
        identity = self.check(task)
        if self.loaded is None:
            print(f"Загрузка и прогрев {self.name} · K={self.action_steps} · {self.entry['checkpoint']}")
            model = runtime.load_model(ROOT, self.name, checkpoint=self.entry, action_steps=self.action_steps)
            runtime.warmup_policy(ROOT, *model, task)
            self.identity = identity
            self.check(task)
            self.loaded = model
        else:
            print(f"{self.name} уже на GPU. Начинаю новый эпизод.")
        return self.loaded

    def finish_episode(self):
        if self.loaded is not None:
            import torch
            for component in self.loaded:
                component.reset()
            # Release transient tensors for MPlib, keeping the model on the GPU.
            gc.collect()
            torch.cuda.empty_cache()


def run_s(session, folder, p, c, b, robot, alignment, verify, optics, stop, seconds, model):
    policy, pre, post = model.loaded
    print(f"Проверка HOME пройдена. Проверка {model.name} без движения.")
    # Day 3 uses the same fixed, calibrated HOME for all weights.
    training = cli.start_profile(ROOT, "S")
    for live in (False, True):
        if stop():
            raise core.StopRequested("STOP")
        if live:
            print("Модель принимает решения по новым кадрам. Прогноз может измениться.")
            print("Оставайтесь у выключателя, уберите руки и проверьте свободный ход и кабели.")
            pick.confirm(f"Один запуск {model.name} с K={model.action_steps} на {seconds:g} с. Рука удержит конечную позу.")
        model.check(c["task"])
        name = "start" if live else "dry_start"
        q, controls = verify_pose(robot, c, b, optics, verify, name, alignment, at_home=True)
        out = session / "attempts" / folder.name if live else folder / "dry"
        out.mkdir(parents=True, exist_ok=False)
        duration = seconds if live else max(3., model.action_steps/c["fps"] + core.policy_delay(c))
        core.write(out / "attempt.json", dict(model.metadata(), requested_seconds=duration, dry_run=not live,
                   seed=42, trial=None, teleop=False, save_queries=True, session_config=c,
                   config_sha256=core.digest(session/"config.json"), training_profile=training,
                   correction_sha256=core.digest(d3.PROFILE), delta_deg=p["delta_deg"],
                   profile_id=b.mapping.profile_id, home_report=str(folder/"home.json"), optics={"mode":"off"}))
        core.write(out/"start.json", core.training_home(b, q, c, training, enforce=True))
        core.write(out/"physical_start.json", core.read(folder/(name+".json")))
        core.write(out/"optics.json", dict(mode="off", controls=controls))
        core.write(out/"status.json", dict(status="PREPARING", physical_commands_enabled=False))
        policy.reset()
        pre.reset()
        post.reset()
        if stop():
            raise core.StopRequested("STOP")
        print("Запись", out)
        result = runtime.run_loop(robot, c, b, out, policy=policy, pre=pre, post=post,
                                  seconds=duration, stop=stop, seed=42, send=live, prepared=True,
                                  start_profile=training, save_queries=True, retry_camera_skew=True,
                                  start_check=alignment.check_start)
        if live:
            stats = core.read(out/"status.json")
            print(result, stats["frames"], "кадров · удержание", stats["hold"])
            if result != "TIME_LIMIT_REACHED":
                raise core.StopRequested(stats["error"] or result)
        else:
            check_preview(out, b, q, model.action_steps)


def move_to_home(robot, folder, c, b, optics, alignment, verify, sink, stop):
    """The native lab command and make vla use the same return and readback."""
    if stop():
        raise core.StopRequested("STOP before HOME")
    verify_pose(robot, c, b, optics, verify, "before_home", alignment, at_home=False)
    print("Подтверждайте только с пустым захватом без контакта. Проверьте путь локтя, губок и кабеля.")
    print("После подвода проверяется стабильность HOME по правилу make pick.")
    print("Нужна устойчивая опора при снятом удержании. Уберите руки, оставайтесь у выключателя.")
    print("Ctrl+C может запоздать. После возврата удержание останется включено.")
    if alignment.c["empty_gripper_trim"]:
        print("Доводка пустых губок может временно уменьшить цель до 1,1 п. п. ниже HOME.")
        print("После доводки проверяется исходная цель. При контакте отмените запуск.")
    pick.confirm("Один возврат в HOME S. После возврата удержание останется включённым.")
    verify_pose(robot, c, b, optics, verify, "confirmed_start", alignment, at_home=False)
    try:
        home = alignment.align(robot, sink, stop)
    except BaseException as exc:
        core.write(folder/"home.json", dict(state="UNCONFIRMED", error=repr(exc)))
        raise
    core.write(folder/"home.json", home)
    if home["state"] in RESIDUAL_STATES and alignment.allow_pick_residual:
        print(home["state"], "· HOME стабильна. Допуски, ° и п. п.", home["acceptance_native"])
    elif home["state"] != "VERIFIED" or not home["within_tolerance"]:
        raise ValueError("HOME не подтверждена")
    print("Отклонение от HOME, ° и п. п.", np.round(home["delta_native"], 3))
    return home["state"]


def execute(session, folder, p, c, b, alignment, verify, stop, args, model):
    if stop():
        raise core.StopRequested("STOP")
    if not args.home_only:
        model.check(c["task"])
        runtime.probe_video(c)
    optics = cli.LensCorrection(ROOT, c["cameras"], "off", verify_all=True)
    sink = cli.sink_at(folder/"home.jsonl")
    robot = runtime.make_robot(c, session, b)
    try:
        runtime.connect(robot, armed=False, c=c, sink=sink)
        state = move_to_home(robot, folder, c, b, optics, alignment, verify, sink, stop)
        if args.home_only:
            return state
        run_s(session, folder, p, c, b, robot, alignment, verify, optics, stop, args.seconds, model)
    finally:
        runtime.cleanup(robot, False, sink)
        sink.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("live", "preview", "demo"):
        mode.add_argument("--"+name, dest="mode", action="store_const", const=name)
    parser.add_argument("--session", type=Path, default=Path("outputs/lab/day02_lelab"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--capture", type=Path)
    source.add_argument("--scene", type=Path, help="Reuse a calibrate-scene registration for --demo only")
    parser.add_argument("--seconds", type=float, default=10.)
    parser.add_argument("--model", default="S_dense500_90k", help="Name in configs/inference.yaml")
    parser.add_argument("--settings", type=Path, default=Path("configs/inference.yaml"))
    parser.add_argument("--action_steps", "--action-steps", type=int, default=20, metavar="K",
                        help="Execute K predicted actions between queries (1..50, default 20)")
    parser.add_argument("--home-only", action="store_true")
    add_relaxed_option(parser)
    parser.add_argument("--offer-correction", action="store_true",
                        help="After policy control ends normally, offer one supervised MPlib correction")
    parser.add_argument("--series", action="store_true",
                        help="After a completed correction and HOME, offer a fresh policy episode")
    args = parser.parse_args(argv)
    if not 1 <= args.action_steps <= 50:
        parser.error("Use 1 <= action_steps <= 50")
    if args.series and not args.offer_correction:
        parser.error("--series requires --offer-correction")
    if args.offer_correction and (args.mode != "live" or args.home_only):
        parser.error("--offer-correction requires a live policy attempt")
    if (args.mode == "demo") != bool(args.capture or args.scene):
        parser.error("--demo requires --capture or --scene, live modes require fresh observations")
    if not np.isfinite(args.seconds) or args.seconds <= 0 or (args.home_only and args.mode != "live"):
        parser.error("Use positive seconds and --home-only only with --live")
    if Path.cwd() != ROOT:
        parser.error(f"Use make -C {ROOT} vla")
    live = args.mode == "live"
    if live and not sys.stdin.isatty():
        parser.error("Нужен оператор у терминала")
    session = args.session.resolve()
    model = SPolicy(args.model, args.action_steps, args.settings)
    while True:
        if args.series and os.path.lexists(session/"STOP"):
            raise core.StopRequested("STOP перед новым эпизодом")
        result = episode(args, session, model)
        if not args.offer_correction:
            return result
        # The robot is disconnected and the lock released. Bind the correction
        # to exactly this completed attempt, never to the latest directory.
        print("Оставьте руку и предметы на месте. Далее выберите коррекцию, возврат или выход.")
        command = ["live", "--session", str(session), "--after-s", result]
        if args.relaxed:
            command.append("--relaxed")
        if not args.series:
            sys.stdout.flush()
            return os.execve(sys.executable, [sys.executable, "-Bu", "-m", "tools.so101_lab.collect", *command],
                             dict(os.environ, SO101_VIDEO_ENCODER="cpu"))
        model.finish_episode()
        from . import collect
        previous = os.environ.get("SO101_VIDEO_ENCODER")
        os.environ["SO101_VIDEO_ENCODER"] = "cpu"
        try:
            final_home = collect.main(command)
        finally:
            if previous is None:
                os.environ.pop("SO101_VIDEO_ENCODER", None)
            else:
                os.environ["SO101_VIDEO_ENCODER"] = previous
        if final_home not in ACCEPTED_HOME:
            return


def episode(args, session, model):
    live = args.mode == "live"
    p, config, b = d3.load(session)
    c = cli.policy_config(ROOT, b, dict(config, home_native=p["home_target_native"]), model.name)
    core.validate_session(c, True)
    if live and cli.preflight(ROOT, session, armed=True)["config"] != config:
        raise ValueError("Изменилась сессия")
    if live and not args.home_only:
        # Fail before any camera or arm I/O, and keep the scene capture fresh.
        if os.path.lexists(session/"STOP"):
            raise core.StopRequested("STOP")
        model.get(c["task"])
        if os.path.lexists(session/"STOP"):
            raise core.StopRequested("STOP")
    if args.series:
        print(f"{model.name} + DAgger · K={model.action_steps} · {args.seconds:g} с · HOME → VLA → подхват MPlib → HOME")
        print("Подготовьте следующую раскладку. Захват пуст, оба предмета и крестики видны.")
        print("Не тянитесь под руку. Уберите руки. Подвод и движение подтверждаются отдельно.")
        pick.confirm("Снять новую сцену без движения.")
    folder = ROOT/"outputs"/("vla_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    folder.mkdir()
    print(f"{model.name} · K={model.action_steps} · LeLab + поправки 90% · 20 Гц ·", folder)
    marks = None
    if args.scene:
        cap, marks = pick.saved_registration(args.scene, session)
    else:
        if live:
            pick.optics(session)
        cap = args.capture or pick.observe(session, folder.name, config)
    alignment, verify = prepare(session, cap, folder, p, c, b, marks, args.home_only, args.relaxed)
    if not live:
        print("Только расчёт пути в HOME. Без движения.")
        return
    with core.device_lock(c), ExitStack() as stack:
        def stop():
            return os.path.lexists(session/"STOP")

        def halt(*_):
            raise core.StopRequested("Остановка оператором")

        for sig in (signal.SIGTERM, signal.SIGHUP):
            stack.callback(signal.signal, sig, signal.signal(sig, halt))
        state = execute(session, folder, p, c, b, alignment, verify, stop, args, model)
    if args.offer_correction:
        return folder.name
    return state


if __name__ == "__main__":
    try:
        main()
    except (pick.Cancelled, EOFError):
        print("Отменено. Повторного запуска нет.")
    except (KeyboardInterrupt, core.StopRequested) as exc:
        sys.exit(f"Остановлено. Проверьте удержание. {exc}")
    except Exception as exc:
        sys.exit(f"{type(exc).__name__} — {exc}. Проверьте удержание. Автоповтора нет.")
