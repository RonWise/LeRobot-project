"""Supervised SIM/REAL collection and optional MPlib takeover from a stopped S attempt."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from . import day3_mplib as d3, paired_data as data, pick, vision
from .day3_mplib import ROOT, core
from .pick_home import ACCEPTED_HOME, add_relaxed_option, hold_limits


def parent(session, name, live):
    """Only a normal control horizon with a recorded final hold can seed an intervention."""
    attempts = session / "attempts"
    candidates = [p for p in attempts.iterdir() if p.is_dir()]
    if not candidates or Path(name).name != name or name in (".", ".."):
        raise ValueError("Укажите имя запуска S в attempts или latest")
    latest = max(candidates, key=lambda p: (p.stat().st_mtime_ns, p.name))
    path = latest if name == "latest" else attempts / name
    if path.is_symlink() or (live and path != latest):
        raise ValueError("На роботе можно продолжить только последнюю попытку")
    request = core.read(path / "attempt.json")
    status = core.read(path / "status.json")
    identity = {}
    if "protocol" in request:
        k = request.get("action_steps")
        sha = request.get("checkpoint_files", {}).get("model.safetensors", {}).get("sha256", "")
        if (request["protocol"] != "day3_vla" or not request.get("model") or not request.get("checkpoint")
                or type(k) is not int or not 1 <= k <= 50 or status.get("action_steps") != k
                or len(sha) != 64 or any(ch not in "0123456789abcdef" for ch in sha)):
            raise ValueError("Не подтверждены модель и параметры попытки VLA")
        identity = dict(model=request["model"], checkpoint=request["checkpoint"], action_steps=k, model_sha256=sha)
    elif request["model"] != "S":
        raise ValueError("Для архивной попытки ожидается S")
    if (request["dry_run"] is not False or request["teleop"] is not False
            or request["correction_sha256"] != core.digest(d3.PROFILE)
            or request["config_sha256"] != core.digest(session / "config.json")
            or status["status"] != "TIME_LIMIT_REACHED" or status["physical_commands_enabled"] is not True
            or status["control_status"] != "TIME_LIMIT_REACHED" or status["frames"] < 1
            or status.get("recording_error") or status["hold"]["status"] != "SENT"
            or status.get("error") and not status["error"].startswith("TimeLimitReached(")):
        raise ValueError("Нужна штатная остановка S по времени с подтверждённой командой удержания")
    files = ("attempt.json", "status.json", "physical_start.json", "telemetry.jsonl")
    return dict(attempt=path.name, frames=status["frames"], files={k:core.digest(path/k) for k in files}, **identity)


def check_takeover(session, source, pose, objects, c, b, *, capture=None, relaxed=False):
    path = session / "attempts" / source["attempt"]
    with (path / "telemetry.jsonl").open() as stream:
        hold, = [e for e in map(json.loads, stream) if e["event"] == "final_hold"]
    q = np.array([hold["native"][k] for k in b.names], float)
    report = core.home_error(pose, q, c)
    # The logged final_hold is a command. MPlib starts at the subsequent measured
    # pose and will check that start again after planning, before the first write.
    if relaxed or (capture is not None and set(report["outside"]) == {"gripper"}):
        if capture is None:
            raise ValueError("Для подхвата нужны измерения после остановки S")
        with (capture / "readback.jsonl").open() as stream:
            samples = [e["native"] for e in map(json.loads, stream) if e["event"] == "readback"][-6:]
        recent = np.asarray([*samples, pose], float)
        spread = core.home_limits(c, "settle_tolerance")
        limit = hold_limits(c) if relaxed else np.r_[spread[:5], 1.]
        if recent.shape != (7, 6) or not np.isfinite(recent).all():
            raise ValueError("Подхват после S требует шести корректных замеров и позы снимка")
        for name, span, max_span, offset, max_offset in zip(
                b.names, np.ptp(recent, axis=0), spread, np.max(np.abs(recent-q), axis=0), limit):
            if span > max_span:
                raise ValueError(f"Поза после S нестабильна. {name}, разброс {span:.3f} > {max_span:g}")
            if offset > max_offset:
                raise ValueError(f"Подхват после S. {name}, отклонение от удержания {offset:.3f} > {max_offset:g}")
        print("Поза после S стабильна. Отклонение от команды удержания, ° и п. п.",
              np.round(report["delta_native"], 3))
    elif report["outside"]:
        raise ValueError(f"Подхват после S. Отклонение от команды удержания, ° и п. п. {report['outside']}")
    vision.require_fresh(core.read(path / "physical_start.json")["objects"], objects)
    return b.mapping.driver_command(q)[1]["encoder_ticks"].astype(int).tolist()


class Collector:
    def __init__(self, args):
        self.end_series = False
        self.final_home = None
        self.live = args.mode == "live"
        self.relaxed = getattr(args, "relaxed", False)
        self.session = args.session
        self.recovery = args.after_s is not None
        self.source = parent(args.session, args.after_s, self.live) if self.recovery else None
        if self.recovery:
            print("Подхват после", self.source["attempt"], "из измеренной позы.")

    def choose_correction(self):
        """One local choice after S. Cancellation never authorizes a return."""
        from . import vla
        print("Захват пуст, удержание включено. Рука и предметы неподвижны, руки убраны.")
        print("Если S промахнулась без касания, Enter начнёт проверку сцены для MPlib.")
        print("Если перенос уже выполнен, h подготовит только возврат в HOME с отдельным Enter.")
        print("При упоре, контакте, пропаже обзора или аварийной остановке выберите q.")
        pick.flush_keyboard()
        reply = input("[1/3] Enter — подхват, h — только HOME, q — выход без движения. ").lower()
        if reply == "":
            return True
        if reply != "h":
            raise pick.Cancelled
        command = ["--live", "--home-only", "--session", str(self.session)]
        if self.relaxed:
            command.append("--relaxed")
        self.final_home = vla.main(command)
        print(f"Возврат в HOME завершён ({self.final_home}). Запись S сохранена без пары MPlib.")
        return False

    def check_origin(self, folder, cap, p, c, b):
        if self.recovery:
            measured = d3.measured_capture(cap, p, c, b, verbose=False)
            hold = check_takeover(self.session, self.source, measured, core.read(folder/"objects.json"),
                                  c, b, capture=cap, relaxed=self.relaxed)
        self.origin = dict(kind="correction" if self.recovery else "planner", parent=self.source,
                           session=self.session.name, task=c["task"], profile=core.digest(d3.PROFILE),
                           config=core.digest(self.session/"config.json"), delta_deg=p["delta_deg"],
                           model_home=p["home_s_rad"], objects=core.read(folder/"objects.json"), relaxed=self.relaxed,
                           appearance=data.appearance_proof(folder))
        if self.recovery:
            self.origin["hold_ticks"] = hold
            self.origin["measured_start_native"] = np.asarray(measured).tolist()
            self.origin_path = folder / "source.json"
        core.write(folder / "source.json", self.origin)
        # Make exported attempts understandable even if the session is later recalibrated.
        core.write(folder / "recording_config.json", dict(session=c, profile=p,
                   marks=core.read(core.read(folder / "day03.json")["points"]),
                   front_intrinsics=core.read(d3.INTRINSICS)))

    def verify_parent(self):
        if self.recovery and (self.source != parent(self.session, self.source["attempt"], self.live)
                              or core.read(self.origin_path) != self.origin):
            raise ValueError("Попытка S изменилась во время планирования")

    def simulation(self, folder, track, b):
        raw = folder / data.SIM
        if core.read(raw / "metadata.json")["task_instruction"] != self.origin["task"]:
            raise ValueError("Task mismatch")
        with np.load(raw / "trajectory.npz", allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays["commanded_action"], arrays["applied_action"])
            np.testing.assert_allclose(b.model(track[3]), arrays["commanded_action"], atol=1e-6, rtol=0)
        data.export(folder / "pair", [raw], "sim")
        print("Проверен LeRobot SIM", folder / "pair/sim")

    def save_recording(self, folder, b, report):
        """Keep the measured track even if the late HOME observation or review fails."""
        print("Сохраняю траекторию и обе камеры в LeRobot REAL…", flush=True)
        report["timing"] = data.publish_real(folder, self.capture, b, self.origin["task"])
        core.write(folder / "pick.json", report)
        if self.live and self.recovery:
            # The review copy is optional. Its CPU encoder never owns the terminal,
            # cameras, CUDA state, or files used to approve the training pair.
            try:
                with (folder / "S_DAgger.log").open("w") as log:
                    subprocess.Popen([sys.executable, "-Bu", "-m", "tools.so101_lab.dagger_video",
                                      str(folder.resolve()), "--session", str(self.session.resolve())],
                                     cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
                print("В фоне собирается видео S + DAgger", folder / "S_DAgger.mkv")
            except OSError as exc:
                print("Не удалось запустить сборку обзорного видео", exc, file=sys.stderr)

    def complete(self, folder, report):
        status = core.read(folder/data.REAL/"status.json")
        self.end_series = report["home_status"] in ("UNCONFIRMED", "DRIFT")
        if report["home_status"] == "UNCONFIRMED":
            if not data.completed_before_timeout(report, status, report["frames"]):
                raise ValueError("Нет завершённого трека перед доводкой HOME")
        elif status["state"] != "COMPLETE" or report["home_status"] not in (*ACCEPTED_HOME, "DRIFT"):
            raise ValueError("Трек не завершён")
        if "timing" not in report:
            raise ValueError("Нет проверенной записи REAL")
        if core.read(folder/"source.json") != self.origin:
            raise ValueError("Параметры эпизода изменились")
        print("Видео и данные", folder / "pair/real")
        if self.end_series:
            print("HOME не подтверждена. Оцените только перенос. После оценки серия завершится.")
        print("Примите эпизод только если кубик поднят, перенесён и оставлен на площадке без вмешательства.")
        pick.flush_keyboard()
        reply = input("Enter — принять пару, n — отклонить, q — отклонить и выйти. ").lower()
        accepted = reply == ""
        report.update(physical_success=accepted)
        core.write(folder/"pick.json", report)
        core.write(folder/"pair/decision.json", dict(accepted=accepted, id=folder.name, frames=report["frames"],
                   inventory=data.inventory(folder) if accepted else {}))
        print("Пара принята." if accepted else "Запись сохранена и исключена из экспорта.", folder)
        if reply not in ("", "n"):
            raise pick.Cancelled
        if self.recovery and not self.end_series:
            self.final_home = report["home_status"]
            print(f"DAgger · возврат в HOME завершён ({self.final_home}). Удержание включено.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("op", choices=("live", "demo", "export"))
    parser.add_argument("--session", type=Path, default=Path("outputs/lab/day02_lelab"))
    parser.add_argument("--episodes", type=int, help="Maximum number of supervised attempts")
    parser.add_argument("--after-s", metavar="ATTEMPT", help="Intervention from latest or a named attempt")
    add_relaxed_option(parser)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--capture", type=Path)
    inputs.add_argument("--scene", type=Path)
    parser.add_argument("--extra", action="append", type=Path, default=[], help="Additional view from the same setup")
    parser.add_argument("--table-mm", type=float, nargs=5)
    parser.add_argument("--out", type=Path, help="New directory for collect-export")
    parser.add_argument("--real-manifest", type=Path,
                        help="Export frozen planner and correction groups as separate REAL datasets")
    parser.add_argument("--accept-finished", type=Path, metavar="RUN",
                        help="Confirm successful transfer without assistance after a final HOME timeout")
    parser.add_argument("--kind", choices=("all", "planner", "correction"))
    args = parser.parse_args(argv)
    args.session = args.session.resolve()
    if Path.cwd() != ROOT:
        parser.error(f"Use make -C {ROOT} collect-real")
    if args.op != "demo" and (args.capture or args.scene):
        parser.error("Archived data is only valid for collect-demo")
    if args.op == "export":
        if args.after_s or args.episodes is not None or args.table_mm or args.extra or args.relaxed:
            parser.error("Export takes --out, --kind and --accept-finished or --real-manifest")
        if args.real_manifest:
            if args.kind or args.accept_finished:
                parser.error("The REAL manifest already fixes the two groups and operator decisions")
            target = args.out or Path("outputs") / ("real_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
            return data.export_real_groups(target, args.real_manifest)
        target = args.out or Path("outputs") / ("paired_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        if args.accept_finished:
            if target.exists():
                raise FileExistsError(target)
            data.accept_finished(args.accept_finished, args.kind or "all")
        data.aggregate(target, args.kind or "all")
        return
    if args.out or args.kind or args.accept_finished or args.real_manifest or (args.episodes is not None and args.episodes < 1):
        parser.error("Expected --episodes >= 1. Export options require collect-export.")
    args.mode = args.op
    single = args.op == "demo" or args.after_s is not None
    if single and args.episodes not in (None, 1):
        parser.error("One attempt per demo or intervention")
    attempts = 0
    while args.episodes is None or attempts < args.episodes:
        args.collector = Collector(args)
        result = pick.attempt(args)
        if result is not None:
            raise ValueError("Раскладка изменилась. План отменён до движения.")
        attempts += 1
        if single or args.collector.end_series:
            return args.collector.final_home


if __name__ == "__main__":
    try:
        main()
    except (pick.Cancelled, EOFError):
        print("Сбор завершён. Повтора нет.")
    except (OSError, ValueError, RuntimeError, AssertionError, KeyboardInterrupt) as exc:
        sys.exit(f"Остановка. {exc}\nНа стенде проверьте удержание. Автоповтора нет.")
