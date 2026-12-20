"""Start the installed LeRobot CLI without replacing any part of its control loop."""
from contextlib import contextmanager, ExitStack
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from openreal2sim.learning.so101.lab_deployment.core import (
    relative_limits, StopRequested, write,
)


def command(session, config, dataset, meta):
    robot = config["robot"]
    calibration = (session / robot["calibration_dir"]).resolve()
    cmd = [
        str(Path(sys.executable).with_name("lerobot-replay")),
        "--robot.type=so101_follower",
        f"--robot.port={robot['port']}",
        f"--robot.id={robot['id']}",
        f"--robot.calibration_dir={calibration}",
        "--robot.use_degrees=true",
        "--robot.disable_torque_on_disconnect=false",
        f"--dataset.repo_id={meta['repo_id']}",
        f"--dataset.root={dataset.resolve()}",
        "--dataset.episode=0",
        f"--dataset.fps={meta['fps']}",
        "--play_sounds=false",
    ]
    limits = relative_limits(config)
    if limits is not None:
        cmd.append("--robot.max_relative_target=" + json.dumps(limits))
    return cmd


def camera_command(cam, dest):
    fmt = {"MJPG": "mjpeg", "YUYV": "yuyv422"}[cam["fourcc"]]
    dev = cam["index_or_path"]
    dev = f"/dev/video{dev}" if isinstance(dev, int) else dev
    codec = ["-c:v", "copy"] if fmt == "mjpeg" else ["-c:v", "ffv1", "-threads", "2"]
    return ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "v4l2", "-input_format", fmt,
            "-framerate", str(cam["fps"]), "-video_size", f"{cam['width']}x{cam['height']}",
            "-i", str(dev), "-an", *codec, "-n", str(dest)]


def finish_camera(proc):
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=5)


@contextmanager
def video_files(cameras, out, status):
    # Independent videos, not state/action samples. Never gate a motor command on a camera.
    with ExitStack() as stack:
        streams = {}
        for role, cam in cameras.items():
            dest = out / (role + ".mkv")
            log = stack.enter_context((out / (role + ".log")).open("wb"))
            proc = subprocess.Popen(camera_command(cam, dest), stdin=subprocess.DEVNULL,
                                    stderr=log, start_new_session=True)
            stack.callback(finish_camera, proc)
            streams[role] = (proc, dest)
        if streams:
            deadline = time.monotonic() + 6
            while True:
                if any(p.poll() is not None for p, _ in streams.values()) or time.monotonic() >= deadline:
                    raise RuntimeError(f"Camera startup failed before replay. See {out}")
                if all(path.is_file() for _, path in streams.values()):
                    break
                time.sleep(.05)
        try:
            yield
        finally:
            ended = {k: proc.poll() is not None for k, (proc, _) in streams.items()}
            stack.close()
            status["videos"] = {k: ("INTERRUPTED" if ended[k] or not path.is_file()
                                   or not path.stat().st_size else "SAVED")
                                for k, (_, path) in streams.items()}


def launch(cmd, stopfile):
    # Only the operator's stop request can interrupt the child from this process.
    # No stdin means an unexpected calibration prompt cannot write an old profile.
    if os.path.lexists(stopfile):
        raise StopRequested("STOP before replay")
    interrupted = False

    def stop(*_):
        nonlocal interrupted
        interrupted = True

    with ExitStack() as stack:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            previous = signal.signal(sig, stop)
            stack.callback(signal.signal, sig, previous)
        if interrupted or os.path.lexists(stopfile):
            raise StopRequested("STOP before connection")
        with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, start_new_session=True) as child:
            try:
                while child.poll() is None:
                    if interrupted or os.path.lexists(stopfile):
                        raise StopRequested("Operator STOP")
                    time.sleep(.05)
            finally:
                if child.poll() is None:
                    child.send_signal(signal.SIGINT)
            if interrupted or os.path.lexists(stopfile):
                raise StopRequested("Operator STOP")
            if child.returncode:
                raise subprocess.CalledProcessError(child.returncode, cmd)


def run(args, session, c, path, meta, check_start, *, after_replay=None):
    if not args.operator_present or not sys.stdin.isatty():
        raise ValueError("Native replay requires an operator at the terminal")
    cmd = command(session, c, path / "dataset", meta)
    print("Штатный lerobot-replay. Нет остановки по отклонению от симуляции.")
    print("При старте удержание кратко выключится. После выхода может сохраняться последняя цель.")
    print("Проверьте опору, свободный путь и кабели. Уберите руки, держите выключатель рядом.")
    task = "проиграть один трек" if after_replay is None else "проиграть один трек с доводкой HOME"
    if input(f"Enter — проверить старт и {task}. q + Enter — отмена. ").strip():
        print("Отменено. Команды не отправлены.")
        return
    check_start()
    out = session / "replays" / (datetime.now().strftime("%Y%m%d_%H%M%S_%f_native_") + args.name)
    out.mkdir(parents=True, exist_ok=False)
    print("Log:", out, flush=True)
    write(out / "request.json", dict(command=cmd, track=meta, session_config=c))
    status = dict(mode="lerobot-replay", state="STARTING", expected_frames=meta["frames"])
    try:
        with video_files(c["cameras"] if args.record else {}, out, status):
            status["state"] = "RUNNING"
            write(out / "status.json", status)
            launch(cmd, session / "STOP")
            if after_replay is not None:
                if os.path.lexists(session / "STOP"):
                    raise StopRequested("STOP after replay")
                status.update(replay="CLI_COMPLETED", state="ALIGNING_HOME")
                write(out / "status.json", status)
                print("Возврат завершён. Идёт доводка HOME, руки держите вне рабочей зоны.", flush=True)
                status["home"] = after_replay(out)
            status["state"] = "CLI_COMPLETED"
    except BaseException as exc:
        status.update(state="STOPPED" if isinstance(exc, (StopRequested, KeyboardInterrupt)) else "ERROR",
                      error=repr(exc))
        raise
    finally:
        write(out / "status.json", status)
        print(status, flush=True)
        print("Проверьте удержание. Автоповтора нет.")
    return out
