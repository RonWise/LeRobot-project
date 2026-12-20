"""One supervised MPlib episode. Only --live permits physical replay and records paired data."""
import argparse
import contextlib
from datetime import datetime
import os
from pathlib import Path
import shutil
import subprocess
import sys
import termios
import time
from types import SimpleNamespace

import cv2
import numpy as np

from . import day2_crosses, day2_focus, day2_scene, day3_mplib as d3, vision
from .day3_mplib import ROOT, INTRINSICS, TRACK, cli, core
from .pick_home import RESIDUAL_STATES, Alignment, Cancelled, add_relaxed_option, check_pick_start

SIM = "lerobot-project-simulation"
PLANNER = "openreal2sim/simulation/maniskill/scripts/run_rc5_unified.py"


def flush_keyboard():
    # Ignore keystrokes queued during the preceding calculation.
    if sys.stdin.isatty():
        termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)


def confirm(message):
    flush_keyboard()
    if input(message + "   Enter — продолжить, q — отмена. "):
        raise Cancelled


def show(path):
    print(path.resolve(), flush=True)
    if shutil.which("xdg-open"):
        subprocess.Popen(["xdg-open", str(path.resolve())], stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


@contextlib.contextmanager
def simulation_ready():
    """Reuse a running simulator. Stopped containers may hold a stale Xauthority bind mount."""
    result = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", SIM],
                            text=True, capture_output=True)
    temporary = result.stdout.strip() != "true"
    name = SIM
    if temporary:
        env = dict(os.environ, XAUTHORITY="/dev/null", HOST_UID=str(os.getuid()), HOST_GID=str(os.getgid()))
        name = f"so101-pick-{os.getpid()}-{time.time_ns()}"
        compose = ["docker", "compose"]
        if Path(".env").exists():
            compose += ["--env-file", ".env"]
        if not (os.environ.get("COMPOSE_FILE") or (Path(".env").exists() and "COMPOSE_FILE=" in Path(".env").read_text())):
            compose += ["-f", "docker/compose.yml"]
            if Path("docker/compose.links.yaml").exists():
                compose += ["-f", "docker/compose.links.yaml"]
        subprocess.run([*compose, "run", "-d", "--rm", "--name", name,
                        "--no-deps", "--pull", "never", "simulation"], check=True, env=env)
    try:
        subprocess.run(["docker", "exec", "-w", "/app", name, "test", "-f", PLANNER], check=True)
        yield name
    finally:
        if temporary:
            subprocess.run(["docker", "stop", name], check=False)


def observe(session, name, config):
    cap = session / "checks" / name
    with core.device_lock(config), cap.with_suffix(".log").open("x") as log:
        with contextlib.redirect_stdout(log):
            cli.observe(ROOT, session, cap, 1.5, verify_optics=True)
    return cap


def optics(session):
    options = SimpleNamespace(session=session, check=True, apply=False, confirm_geometry=None)
    try:
        day2_focus.run(options)
    except ValueError as exc:
        if "focus/zoom mismatch" not in str(exc):
            raise
        print("Восстанавливаю ручной фокус 0 и 68, zoom 0.")
        options.apply = True
        day2_focus.run(options)


def follow_marks(previous, frame, pairs):
    """Measure all marks again using the last registered frame as a local template."""
    if previous is None or frame is None or previous.shape != frame.shape or len(pairs) not in (6, 8):
        raise ValueError("Нет совместимого опорного кадра")
    left, right = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (previous, frame))
    p = np.float32([r["pixel"] for r in pairs])
    win = (23, 23)

    def flow(a, b, points):
        found, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None, winSize=win, maxLevel=1)
        if found is None or not ok.all() or not np.isfinite(found).all():
            raise ValueError("Видны не все крестики")
        return found

    q = flow(left, right, p)
    back = flow(right, left, q)
    if np.max(np.linalg.norm(back - p, axis=1)) > 1:
        raise ValueError("Неоднозначное соответствие крестиков")
    for a, b in zip(p, q, strict=True):
        first = cv2.getRectSubPix(left, win, tuple(a))
        second = cv2.getRectSubPix(right, win, tuple(b))
        score = cv2.matchTemplate(first, second, cv2.TM_CCOEFF_NORMED).item()
        if min(first.std(), second.std()) < 4 or not score >= .8:
            raise ValueError("Изменился вид одного из крестиков")
    return [dict(xy_mm=r["xy_mm"], pixel=pt.tolist()) for r, pt in zip(pairs, q, strict=True)]


def manual_marks(image, count=6):
    """Exceptional fallback for a rebuilt stand. Only pixels, never typed coordinates."""
    import tkinter as tk
    from PIL import Image, ImageTk
    ui = tk.Tk()
    ui.title(f"SO-101 · Укажите {count} крестиков · Esc для отмены")
    photo = Image.open(image)
    scale = min(1., (ui.winfo_screenwidth()-60)/photo.width, (ui.winfo_screenheight()-150)/photo.height)
    size = tuple(round(n*scale) for n in photo.size)
    ratio = np.array(photo.size) / size
    screen = ImageTk.PhotoImage(photo.resize(size))
    text = tk.StringVar()
    tk.Label(ui, textvariable=text, font=("Sans", 14)).pack()
    canvas = tk.Canvas(ui, width=size[0], height=size[1], highlightthickness=0)
    canvas.pack()
    canvas.create_image(0, 0, image=screen, anchor="nw")
    layout = core.read(day2_crosses.layout_path(count))["points"]
    positions = [f"{r['offset_from_ruler_mm']} мм " + ("слева" if r["xy_mm"][1] < 0 else "справа") for r in layout]
    points = []
    accepted = False

    def draw():
        canvas.delete("mark")
        for i, (x, y) in enumerate(points, 1):
            canvas.create_oval(x-5, y-5, x+5, y+5, outline="lime", width=2, tags="mark")
            canvas.create_text(x+12, y-10, text=str(i), fill="yellow", tags="mark")
        n = len(points)
        hint = f"Крестик {n+1} из {count}, {positions[n]}" if n < count else "Enter — принять точки"
        text.set(hint + "    ·    Backspace — убрать последнюю")

    def click(event):
        if len(points) < count:
            points.append((event.x, event.y))
            draw()

    def save(_):
        nonlocal accepted
        if len(points) == count:
            accepted = True
            ui.quit()

    canvas.bind("<Button-1>", click)
    ui.bind("<BackSpace>", lambda _: (points.pop(), draw()) if points else None)
    ui.bind("<Escape>", lambda _: ui.quit())
    ui.bind("<Return>", save)
    ui.protocol("WM_DELETE_WINDOW", ui.quit)
    draw()
    ui.mainloop()
    ui.destroy()
    if not accepted:
        raise Cancelled
    return [dict(pixel=(ratio*xy).tolist(), xy_mm=r["xy_mm"]) for xy, r in zip(points, layout, strict=True)]


def mark_context(session, count):
    return dict(intrinsics=core.digest(INTRINSICS), layout=core.digest(day2_crosses.layout_path(count)),
                profile=core.digest(d3.PROFILE), session=core.digest(session / "config.json"))


def archived_capture(path, session):
    """Relocate a copied checks/<id> without changing the saved lab files."""
    cap = Path(path)
    if not cap.exists() and cap.is_absolute() and cap.parent.name == "checks":
        return session / "checks" / cap.name
    return cap


def confirmed_scene(session, active):
    """Resolve the operator's registration, never a scene chosen by directory date."""
    if not active.get("scene"):
        raise ValueError("Нет подтверждённой сцены в pick_marks.json. Для архива укажите --scene.")
    folder = Path(active["scene"])
    if folder.is_absolute() and not folder.exists() and folder.parent.name == "outputs":
        folder = Path("outputs") / folder.name
    record = core.read(folder / "registration.json")
    marks = core.read(folder / "marks.json")
    cap = archived_capture(active["capture"], session)
    if (active["context"] != mark_context(session, len(active["pairs"]))
            or active["context"] != record["context"] or active["pairs"] != marks["pairs"]
            or active["sha256"] != marks["source"]["image_sha256"]
            or cap.resolve() != archived_capture(record["capture"], session).resolve()):
        raise ValueError(f"Привязка pick_marks.json не совпадает с регистрацией {folder}")
    return folder, cap


def saved_registration(folder, session):
    """Read an immutable offline calibration without replacing the live anchor."""
    if folder.resolve() == (session / "pick_marks.json").resolve():
        folder, _ = confirmed_scene(session, core.read(folder))
    record = core.read(folder / "registration.json")
    marks = core.read(folder / "marks.json")
    if record["context"] != mark_context(session, len(marks["pairs"])):
        raise ValueError("Calibration context changed")
    for name in ("marks.json", "objects.json", "camera.json", "simulation/scene.json",
                 "scene.yaml", "simulation/table.glb", "report.json"):
        if core.digest(folder / name) != record["hashes"][name]:
            raise ValueError(f"Changed calibration file {name}")
    cap = archived_capture(record["capture"], session)
    day2_scene.checked_pairs(marks, cap/"front_latest.png", INTRINSICS, session)
    return cap, marks


def save_marks(session, cap, marks, scene=None):
    """Only call after the operator has reviewed a live image."""
    image = cap / "front_latest.png"
    day2_scene.checked_pairs(marks, image, INTRINSICS, session)
    core.write(session / "pick_marks.json", dict(
        capture=str(cap.resolve()), pairs=marks["pairs"], sha256=marks["source"]["image_sha256"],
        context=mark_context(session, len(marks["pairs"])), scene=str(scene) if scene else None))


def register(cap, session, p, interactive, *, fresh_count=None, manual=False):
    """Re-measure on this frame. A confirmed scene is shared by pick, S and simulation."""
    image = cap / "front_latest.png"
    source = day2_scene.reference_photo(image, INTRINSICS, session)
    frame = cv2.imread(str(image))
    intr = core.read(INTRINSICS)
    anchor = session / "pick_marks.json"
    count = fresh_count or 6

    def solve(pairs):
        return vision.calibrate(intr, day2_scene.BASE, d3.rebase(pairs, p))

    def track(saved):
        template = Path(saved["capture"]) / "front_latest.png"
        if core.digest(template) != saved["sha256"]:
            raise ValueError("Изменился исходный снимок")
        points = follow_marks(cv2.imread(str(template)), frame, saved["pairs"])
        if saved.get("context"):
            drift = np.linalg.norm(np.array([a["pixel"] for a in points])
                                   - np.array([a["pixel"] for a in saved["pairs"]]), axis=1)
            if max(drift) > 4:
                raise ValueError(f"Метки сдвинулись на {max(drift):.1f} пикс.")
        solve(points)
        return points

    pairs = None
    if not fresh_count and anchor.is_file():
        saved = core.read(anchor)
        if not interactive and os.environ.get("SO101_DOCKER_OFFLINE") == "1":
            saved["capture"] = archived_capture(saved["capture"], session)
        count = len(saved["pairs"])
        if "context" in saved and saved["context"] != mark_context(session, count):
            raise ValueError("Профиль или камера изменились. Повторите make calibrate-scene.")
        try:
            pairs = track(saved)
        except (ValueError, AssertionError, OSError, cv2.error) as exc:
            raise ValueError(f"Проверьте видимость меток и крепление. Повторите make calibrate-scene. {exc}") from exc
    elif not fresh_count:
        ref = p["reference"]
        old = Path(ref["initial_capture"])
        if (old / "latest.json").is_file():
            with contextlib.suppress(ValueError, AssertionError, OSError, cv2.error):
                pairs = track(dict(capture=old, pairs=ref["original_pairs"],
                                   sha256=core.read(old/"latest.json")["image_sha256"]["front"]))
    method = "tracked"
    if pairs is None:
        if not manual:
            try:
                pairs = day2_crosses.register(frame, intr, count)["pairs"]
                solve(pairs)
                method = "detected"
            except (ValueError, cv2.error) as exc:
                if not interactive:
                    raise
                print(f"Автоматическая разметка не удалась ({exc}). Укажите {count} центров.")
                manual = True
        if manual:
            pairs = manual_marks(image, count)
            method = "manual"
    print("Крестики", method, f"· контроль {count-1} и {count}, мм", np.round(solve(pairs)["errors_mm"][-2:], 2))
    return dict(pairs=pairs, source=source, method=method)


def simulate(folder, *, raw=False, recovery_home=None):
    with simulation_ready() as container:
        run_planner(folder, container, raw=raw, recovery_home=recovery_home)


def run_planner(folder, container, *, raw=False, recovery_home=None):
    config = folder / "scene.yaml"
    # Verify the host and Docker see this attempt, including the fresh registration.
    remote = subprocess.check_output(["docker", "exec", "-w", "/app", container,
                                      "sha256sum", str(config)], text=True)
    if remote.split()[0] != core.digest(config):
        raise ValueError("Контейнер видит другую сцену")
    command = ["docker", "exec", "-w", "/app", container, "python", "-u", PLANNER,
               "--config_path", str(config), "--key", vision.KEY, "--output_dir", str(folder/"plan"),
               "--no_lerobot", "--headless", "--num_envs", "1",
               "--planning_workers", "1", "--planning_timeout", "120"]
    if raw:
        command.append("--so101_raw_rgb")
    if recovery_home is not None:
        command.extend(["--so101_recovery_home", *map(str, recovery_home)])
    log = folder / "planner.log"
    print("MPlib и PhysX. Журнал", log, flush=True)
    with log.open("x") as out:
        subprocess.run(command, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, check=True)
    outcome, = core.read(folder / "plan/group_000/outcomes.json")
    if not outcome["success"]:
        raise RuntimeError(f"Моделирование прервано на {outcome.get('stage')}, {outcome.get('reason')}. См. {log}")


def describe(folder, marks):
    print("Координаты от основания в мм, +X к камере, +Y вправо на кадре.")
    objects = core.read(folder / "objects.json")
    for key, label in (("blue_cube", "Кубик"), ("red_plate", "Площадка")):
        obj = objects[key]
        x, y = np.array(obj["xy"]) * 1000
        print(f"{label:10s} X {x:7.1f}   Y {y:+7.1f}   угол {np.degrees(obj['yaw']):+5.1f}°")
    image = cv2.imread(str(folder / "overlay.png"))
    k = core.read(INTRINSICS)
    matrix = np.array(k["K"])
    raw = np.array([r["pixel"] for r in marks["pairs"]], float)
    uv = cv2.undistortPoints(raw[:, None], matrix, np.array(k["distortion"]), P=matrix)
    for i, point in enumerate(uv.reshape(-1, 2), 1):
        centre = np.rint(point).astype(int)
        cv2.circle(image, centre, 8, (50, 255, 60), 2)
        for width, color in [(4, (0, 0, 0)), (2, (50, 255, 60))]:
            cv2.putText(image, str(i), centre+[10, -5], cv2.FONT_HERSHEY_SIMPLEX, .65, color, width)
    if not cv2.imwrite(str(folder / "review.png"), image):
        raise OSError("Не удалось сохранить схему")


def verify_start(obs, config, boundary, p, initial, scene_check, frame, pairs, folder, residual=None):
    actual = boundary.vector(obs)
    core.require_home(boundary, actual, dict(config, home_native=p["home_target_native"]))
    check_pick_start(actual, initial, config, residual, "проверка старта")
    verify_layout(obs, actual, p, scene_check, frame, pairs, folder, "physical_start.json")


def verify_layout(obs, actual, p, scene_check, frame, pairs, folder, filename, *, home_only=False):
    current = cv2.cvtColor(obs["front"], cv2.COLOR_RGB2BGR)
    fresh = follow_marks(frame, current, pairs)
    camera = vision.calibrate(core.read(INTRINSICS), day2_scene.BASE, d3.rebase(fresh, p))
    # Test placement under both registrations. Neither stale marks nor a shifted
    # camera may turn a moved object into a match.
    scene_check(obs)
    objects = vision.detect(camera, current, home_only=home_only)
    vision.require_fresh(core.read(folder / "objects.json"), objects)
    core.write(folder / filename, dict(native=actual.tolist(), marks=fresh, objects=objects))


def replay_once(folder, session, p, config, boundary, verified, image, pairs, alignment, before=None, *, collector=None):
    from .replay import cli as app
    meta, dataset, states, actions = verified
    path = folder / TRACK
    if not sys.stdin.isatty():
        raise ValueError("Для движения нужен оператор в терминале")
    expected = {key: core.digest(folder / key) for key in ("camera.json", "objects.json", "scene.yaml")}
    name = folder.name
    args = SimpleNamespace(name=name, record=True, operator_present=True)

    def fresh():
        if cli.preflight(ROOT, session, armed=True)["config"] != config:
            raise ValueError("Изменились параметры сессии")
        for key, sha in expected.items():
            if core.digest(folder / key) != sha:
                raise ValueError(f"Файл изменился после проверки: {key}")
        current, _, _, _ = app.load_track(path, boundary, config)
        if current != meta:
            raise ValueError("Трек изменился после проверки")
        check = app.prepared_scene(folder, meta)
        residual = None

        def verify(obs):
            if collector and collector.recovery:
                actual = boundary.vector(obs)
                core.require_settled_home(core.home_error(actual, states[0], config), "поза подхвата")
                verify_layout(obs, actual, p, check, image, pairs, folder, "physical_start.json")
                return
            verify_start(obs, config, boundary, p, states[0], check, image, pairs, folder, residual)
            return residual

        if collector:
            collector.verify_parent()
        pose = SimpleNamespace(command="pose", name=name, record=False)
        if before is not None:
            # First verify the measured pose and both objects, with torque unchanged.
            def verify_origin(obs):
                actual = boundary.vector(obs)
                core.require_settled_home(core.home_error(actual, before.last, config), "перед HOME")
                verify_layout(obs, actual, p, check, image, pairs, folder, "before_home.json")

            if not np.allclose(states[0], before.nominal, rtol=0, atol=1e-5):
                raise ValueError("Начало трека не совпало с целью подвода HOME")
            app.physical(pose, session, boundary, config, meta, dataset, before.last[None, :],
                         actions, verify_scene=verify_origin)
            out = folder / "start_home"
            out.mkdir(exist_ok=False)
            print("Выполняется один подвод в HOME. После проверки начнётся перенос.", flush=True)
            result = before.run(session, out)
            # Retain measurements even after a precise HOME. A later one-count
            # fluctuation can cross the boundary in either direction.
            if before.allow_pick_residual and not (collector and collector.recovery):
                residual = before, list(result["settle_samples_native"])
            if result["state"] in RESIDUAL_STATES and residual is not None:
                print(result["state"], "· HOME стабильна. Отклонения, ° и п. п.",
                      np.round(result["delta_native"], 3), flush=True)
            elif result["state"] == "VERIFIED":
                print("HOME подтверждена. Повторно сверяю сцену и позу.", flush=True)
            else:
                raise ValueError("HOME не подтверждена. Перенос отменён.")
            report = core.read(folder / "pick.json")
            core.write(folder / "pick.json", dict(report, start_home=result))
            time.sleep(.8)
        # Re-read from the devices after any alignment. Only the real planned
        # start and an unchanged scene can pass the native replay check.
        if not collector:
            app.physical(pose, session, boundary, config, meta, dataset, states, actions, verify_scene=verify)
        if os.path.lexists(session/"STOP"):
            raise core.StopRequested("STOP")
        (folder/"started").touch(exist_ok=False)
        return verify

    def finish(out):
        report = core.read(folder / "pick.json")
        report.update(replay=str(out), replay_status="CLI_COMPLETED", home_status="ALIGNING")
        core.write(folder / "pick.json", report)
        if collector and collector.recovery:
            print("DAgger · трек завершён. Довожу руку до HOME Day 2 и сверяю энкодеры.", flush=True)
        try:
            if cli.preflight(ROOT, session, armed=True)["config"] != config:
                raise ValueError("Session changed during replay")
            result = alignment.run(session, out)
        except BaseException as exc:
            report.update(home_status="UNCONFIRMED", home_error=repr(exc))
            core.write(folder / "pick.json", report)
            raise
        report.update(home_status=result["state"], home=result)
        core.write(folder / "pick.json", report)
        return result

    with core.device_lock(config):
        if (folder/"started").exists() or (folder/"start_home").exists():
            raise ValueError("План уже запускался")
        print("\n[3/3] ДВИЖЕНИЕ. Проверьте симуляцию и свободный путь. При промахе трек продолжится.")
        print("Не поправляйте кубик на ходу. При опасности отключите питание. Ctrl+C может запоздать.")
        if before is not None:
            print("Сначала рука пройдёт короткий подвод к HOME, затем начнётся перенос.")
            print("Подтверждайте только с пустым захватом. После подвода проверяется стабильность HOME.")
            print("Проверьте опору, зазор над столом и свободный путь от текущей позы.")
        print("После возврата автоматически выполнится доводка HOME по энкодерам.")
        print("Дождитесь проверки HOME. Удержание сохранится, повторного запуска не будет.")
        flush_keyboard()
        if collector:
            from .collect_replay import replay
            out, collector.capture = replay(folder, session, boundary, config, verified, fresh, finish,
                                            collector.recovery)
            return out
        out = app.native.run(args, session, config, path, meta, fresh, after_replay=finish)
        if out is None:
            raise Cancelled
        return out


def pipeline(args):
    # A new measurement needs its own plan, review and operator authorization.
    # Only a placement mismatch before launch can lead back to the first prompt.
    while True:
        change = attempt(args)
        if change is None:
            return
        label = {"blue_cube": "синего кубика", "red_plate": "красной площадки"}[change.name]
        print(f"Изменилась поза {label} на {change.mm:.1f} мм, {change.degrees:.1f}°.")
        print("Старый план отложен. Команд не было. Оставьте предметы на новых местах.")
        print("Для пересчёта по новой раскладке нажмите Enter на шаге 1.")


def verify_docker_demo(folder, session, paired, recovery):
    """Run LeRobot track validation in the workstation learning container, without USB."""
    relative = Path(session).resolve().relative_to(ROOT)
    command = ["docker", "exec", "-w", "/app", "lerobot-project-learning", "/opt/lerobot-v044/bin/python",
               "-Bu", "-m", "tools.so101_lab.day3_mplib", "--session", str(relative),
               "export", "--folder", str(folder), "--demo-report"]
    if paired:
        command.append("--paired")
    if recovery:
        command.append("--recovery")
    subprocess.run(command, check=True, stdin=subprocess.DEVNULL)
    review = core.read(folder / "demo_review.json")
    return review["meta"], np.asarray(review["last_native"])


def attempt(args):
    p, config, boundary = d3.load(args.session)
    offline = args.mode == "demo"
    docker_demo = offline and os.environ.get("SO101_DOCKER_OFFLINE") == "1"
    live = args.mode == "live"
    table = args.table_mm or day2_scene.default_table_mm(p)
    tag = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    collector = getattr(args, "collector", None)
    recovery = bool(collector and collector.recovery)
    relaxed = getattr(args, "relaxed", False)
    prefix = "collect" if collector else "pick"
    folder = Path("outputs") / f"{prefix}_{args.mode}_{tag}"
    print(f"SO-101 · MPlib 90% · 20 Гц · {folder}", flush=True)
    if relaxed:
        print("--relaxed · подхват и HOME по стабильным показаниям. Проверка пути и удержания включена.")
    stages = 3 if live else 2
    if not offline:
        if not sys.stdin.isatty():
            raise ValueError("Запустите из интерактивного терминала")
        if live:
            cli.preflight(ROOT, args.session, armed=True)
            if os.path.lexists(args.session / "STOP"):
                raise core.StopRequested("В сессии установлен STOP")
        for name in ("v4l2-ctl", "ffmpeg") if live else ("v4l2-ctl",):
            if not shutil.which(name):
                raise FileNotFoundError(name)
        print("Один перенос с отдельным Enter перед движением." if live else "Просмотр с живых камер без движения.")
        print("Модель стола, мм (Xmin Ymin Xmax Ymax H)", *table)
        if not args.table_mm:
            print("Используется рабочая область из профиля. Проверьте, что под ней есть стол и путь свободен.")
        if recovery:
            if not collector.choose_correction():
                return
        else:
            print("Пустой захват в области HOME S. Видны все крестики, кубик и площадка. Руки убраны.")
            print("Кубик и площадка могут быть на новых местах. После снимка оставьте их неподвижными.")
            confirm(f"[1/{stages}] Проверить и при необходимости восстановить фокус, снять сцену и считать позу.")
    else:
        print("Демонстрация по файлам. Нет доступа к устройствам и запуска replay на роботе.")
    marks = None
    if offline and getattr(args, "scene", None):
        cap, marks = saved_registration(args.scene, args.session)
    elif offline:
        cap = args.capture or Path(p["reference"]["initial_capture"])
    else:
        optics(args.session)
        cap = observe(args.session, folder.name, config)
    if docker_demo:
        cap = cap.resolve().relative_to(ROOT)
    print("Наблюдение", cap)
    measured = d3.measured_capture(cap, p, config, boundary, verbose=False)
    # A new episode always starts from the same HOME. A takeover continues an existing episode.
    origin = None if recovery or offline else measured
    if marks is None:
        marks = register(cap, args.session, p, not offline)
    points = folder.with_name(folder.name + "_marks.json")
    core.write(points, marks)
    build = SimpleNamespace(session=args.session, capture=cap, points=points, table_mm=table, folder=folder)
    build.prehome = origin is not None
    build.recovery = recovery
    build.fixed_home = not recovery
    build.training = collector is not None
    build.extra = getattr(args, "extra", ())
    build.live = live
    d3.scene(build, p, config, boundary)
    if collector:
        collector.check_origin(folder, cap, p, config, boundary)
    before = None
    precheck = None
    if origin is not None:
        before = Alignment(folder, p, config, boundary, origin, before=True,
                           allow_pick_residual=live and not recovery, relaxed=relaxed)
        precheck = before.preview()
        core.write(folder / "start_home_preview.json", precheck)
        print("Симуляция начнётся из расчётной HOME. Предварительный подвод (°, п. п.)",
              np.round(before.target-origin, 3))
        print("Смещение центра губок в мм", np.round(precheck["clearance"]["tip_midpoint_delta_mm"], 2))
        if live:
            print("Подвод на роботе начнётся только после третьего Enter.")
    describe(folder, marks)
    if not offline:
        show(folder / "review.png")
        rows = "40, 240, 0, 140" if len(marks["pairs"]) == 8 else "40, 240, 140"
        print(f"Проверьте контуры кубика и площадки. Ряды по номерам слева направо, мм от O — {rows}.")
        confirm(f"[2/{stages}] Рассчитать весь перенос и проверить в симуляторе.")
        if marks["method"] != "tracked":
            save_marks(args.session, cap, marks)
    if collector:
        simulate(folder, raw=True, recovery_home=p["home_s_rad"] if recovery else None)
    else:
        simulate(folder)
    if docker_demo:
        meta, last = verify_docker_demo(folder, args.session, bool(collector), recovery)
    else:
        if collector:
            verified = d3.verify(folder, args.session, p, config, boundary, recovery=recovery)
            collector.simulation(folder, verified, boundary)
        else:
            verified = d3.verify(folder, args.session, p, config, boundary)
        meta, last = verified[0], verified[3][-1]
    alignment = Alignment(folder, p, config, boundary, last, relaxed=relaxed)
    preview = alignment.preview()
    print("После трека предусмотрена доводка HOME. Разница с последней целью (°, п. п.)",
          np.round(alignment.nominal - last, 3))
    video = folder / "plan/group_000/episode_0000/rollout.mp4"
    report = dict(mode=args.mode, relaxed=relaxed, capture=str(cap), frames=meta["frames"], fps=meta["fps"],
                  track_digest=meta["digest"], simulation_success=True, physical_success=None,
                  start_home_preview=precheck, home_preview=preview, home_status="NOT_RUN")
    core.write(folder / "pick.json", report)
    print(f"Симуляция успешна. Число команд {meta['frames']}, {meta['frames']/meta['fps']:.2f} с при {meta['fps']} Гц.")
    if not video.is_file() or not video.stat().st_size:
        raise FileNotFoundError(f"Нет видео плана {video}")
    if not offline:
        show(video)
    if not live:
        print("Без движения. Видео", video)
        return
    frame = cv2.imread(str(cap / "front_latest.png"))
    try:
        out = replay_once(folder, args.session, p, config, boundary, verified, frame, marks["pairs"], alignment, before,
                          **({"collector": collector} if collector else {}))
    except vision.SceneChanged as change:
        if (folder / "started").exists() or (folder / "start_home").exists():
            raise
        report.update(status="REPLAN_REQUIRED", reason=str(change))
        core.write(folder / "pick.json", report)
        return change
    report = core.read(folder / "pick.json")
    report.update(replay=str(out), status=core.read(out / "status.json"))
    core.write(folder / "pick.json", report)
    print("Replay завершён. Проверьте опору и удержание. Запись", out)
    if collector and report["home_status"] == "UNCONFIRMED":
        # No further camera or bus connection after the settle timeout.
        collector.save_recording(folder, boundary, report)
        collector.complete(folder, report)
        return
    if report["home_status"] in RESIDUAL_STATES:
        home = report["home"]
        print(home["state"], "· HOME стабильна. Отклонения, ° и п. п.", np.round(home["delta_native"], 3))
    else:
        print("HOME подтверждена энкодерами.")
    time.sleep(.8)
    try:
        final = observe(args.session, folder.name + "_after", config)
    except core.StopRequested:
        raise
    except Exception as exc:
        if collector:
            print("Нет контрольного снимка. Сохраняю выполненный трек только для разбора.")
            report.update(final_capture_error=repr(exc), home_status="UNCONFIRMED")
            collector.save_recording(folder, boundary, report)
            raise
        print(f"Не удалось сохранить дополнительный снимок после проверки HOME: {exc}", file=sys.stderr)
        return
    if collector:
        collector.save_recording(folder, boundary, report)
    measured = core.read(final / "latest.json")["native"]
    err = np.subtract(measured, verified[3][-1])
    settled = core.home_error(measured, p["home_target_native"], config)
    report.update(final_capture=str(final), final_native=measured, error_from_last=err.tolist(),
                  settled_home=settled, home_status=alignment.final_home_status(report["home"], settled))
    core.write(folder / "pick.json", report)
    print("Отклонение от HOME (градусы и раскрытие в п. п.)", np.round(settled["delta_native"], 3))
    if report["home_status"] == "DRIFT":
        if not collector:
            core.require_settled_home(settled, "контроль после доводки")
        print("Поза изменилась после трека. Проверьте удержание и опору.")
    print("Проверьте результат переноса по снимку. Отчёт", folder/"pick.json")
    show(final / "front_latest.png")
    if collector:
        collector.complete(folder, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    for key, help_text in (("live", "One supervised replay with paired SIM/REAL datasets after Enter"),
                           ("preview", "Use live read-only capture, no robot motion"),
                           ("demo", "Archived data only, no hardware or prompts")):
        mode.add_argument("--"+key, dest="mode", action="store_const", const=key, help=help_text)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--scene", type=Path, help="Reuse a calibrate-scene registration for --demo only")
    source.add_argument("--capture", type=Path, help="Override the saved observation for --demo only")
    parser.add_argument("--table-mm", type=float, nargs=5, metavar=("XMIN", "YMIN", "XMAX", "YMAX", "H"))
    parser.add_argument("--session", type=Path, default=Path("outputs/lab/day02_lelab"))
    add_relaxed_option(parser)
    args = parser.parse_args()
    if (args.capture or args.scene) and args.mode != "demo":
        parser.error("--capture and --scene are for --demo only")
    if Path.cwd() != ROOT:
        parser.error("Use make -C " + str(ROOT) + " pick")
    args.session = args.session.resolve()
    try:
        if args.mode == "live":
            from .collect import Collector
            args.after_s = None
            args.collector = Collector(args)
            print("Один перенос с записью SIM и REAL. После выполнения оцените результат.")
        pipeline(args)
    except (Cancelled, EOFError):
        print("Отменено. Автоповтора нет.")
    except KeyboardInterrupt:
        raise SystemExit("Прервано. Проверьте удержание. Повтора нет.") from None
    except (OSError, ValueError, RuntimeError, AssertionError, cv2.error, subprocess.SubprocessError) as exc:
        raise SystemExit(f"Остановка. {exc}\nАвтоматического повтора нет.") from None


if __name__ == "__main__":
    main()
