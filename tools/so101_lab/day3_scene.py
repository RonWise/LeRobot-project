"""Register the current tabletop once. No actuator commands. Archives never activate a scene."""
import argparse
from datetime import datetime
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from openreal2sim.learning.so101.day2_home import set_sim_home
from openreal2sim.learning.so101.tcp_contract import URDFKinematics
from . import day2_crosses, day2_scene, day3_mplib as d3, pick, vision
from .day3_mplib import core, INTRINSICS

SESSION = Path("outputs/lab/day02_lelab")
URDF = Path("assets/robots/so101/so101.urdf")


@lru_cache(maxsize=1)
def geometry():
    parts = []
    for link in ET.parse(URDF).findall("link"):
        for part in link.findall("collision"):
            mesh = part.find("geometry/mesh")
            if mesh is None:
                continue
            path = URDF.parent / mesh.get("filename")
            vertices = np.array([line.split()[1:4] for line in path.read_text().splitlines()
                                 if line.startswith("v ")], dtype=float)
            origin = part.find("origin")
            offset = np.fromstring(origin.get("xyz"), sep=" ")
            rpy = np.fromstring(origin.get("rpy"), sep=" ")
            parts.append((link.get("name"), Rotation.from_euler("xyz", rpy).apply(vertices) + offset))
    return URDFKinematics(URDF), parts


def robot_mask(cam, q):
    """Project the corrected measured pose, not the policy's synthetic initial pose."""
    fk, parts = geometry()
    links = fk.links(q)
    mask = np.zeros(cam["size_wh"][::-1], np.uint8)
    for name, vertices in parts:
        pose = links[name]
        uv = vision.project(cam, vertices @ pose[:3, :3].T + pose[:3, 3])
        cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(uv).astype(np.int32)), 255)
    return mask


def measurement(cap, session, profile):
    p, c, b = profile
    if core.read(cap / "context.json")["config_sha256"] != core.digest(session / "config.json"):
        raise ValueError(f"{cap} belongs to another configuration")
    return b.model(d3.measured_capture(cap, p, c, b, verbose=False))


def apply_sim_profile(section, profile):
    """Use the corrected LeLab model envelope for a policy scene in base_link."""
    sim = section["simulation"]
    set_sim_home(sim)
    sim["sim_config"].update(sim_freq=profile["simulation_hz"], control_freq=profile["control_hz"])
    section["expert"]["joint_limits_rad"] = profile["model_limits_rad"]


def prepare(session, cap, folder, marks, profile, *, archive=True):
    p, c, b = profile
    image = cap / "front_latest.png"
    q = measurement(cap, session, profile)
    pairs = day2_scene.checked_pairs(marks, image, INTRINSICS, session)
    corrected = d3.rebase(pairs, p)
    points = folder.with_name(folder.name + "_base_points.json")
    core.write(points, dict(source=marks["source"], pairs=corrected))
    day2_scene.build(day2_scene.parser().parse_args([
        "--image", str(image), "--points", str(points), "--session", str(session), "--output", str(folder)]))
    config = folder / "scene.yaml"
    cfg = yaml.safe_load(config.read_text())
    apply_sim_profile(cfg["local"][vision.KEY], p)
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    core.write(folder / "marks.json", marks)
    pick.describe(folder, marks)
    cam = core.read(folder / "camera.json")
    review = cv2.imread(str(folder / "review.png"))
    silhouette = robot_mask(cam, q)
    outlines = cv2.findContours(silhouette, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    cv2.drawContours(review, outlines, -1, (240, 180, 0), 2)
    vertices = np.array([[64.64, -30.63, 0], [64.64, 30.63, 0], [64.64, 0, 0]]) / 1000
    left, right, centre = np.rint(vision.project(cam, vertices)).astype(int)
    cv2.line(review, left, right, (255, 255, 255), 3)
    cv2.putText(review, "O", centre, cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 2)
    if not cv2.imwrite(str(folder / "review.png"), review):
        raise OSError("Could not save registration overlay")
    files = ("marks.json", "camera.json", "objects.json", "scene.yaml", "report.json",
             "simulation/scene.json", "simulation/table.glb", "review.png")
    capture = cap.resolve()
    if archive and capture.is_relative_to(d3.ROOT):
        capture = capture.relative_to(d3.ROOT)
    core.write(folder / "registration.json", dict(
        capture=str(capture), context=pick.mark_context(session, len(pairs)),
        base_xyzyaw=p["base_xyzyaw"], measured_q_rad=q.tolist(), fit_count=len(pairs)-2,
        withheld_mm=cam["errors_mm"][-2:], hashes={name: core.digest(folder / name) for name in files}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--session", type=Path, default=SESSION)
    parser.add_argument("--capture", type=Path, help="Offline check only, no camera or activation")
    parser.add_argument("--six", action="store_true", help="Original Day 2 layout")
    parser.add_argument("--manual", action="store_true", help="Click even if the automatic fit works")
    args = parser.parse_args()
    session = args.session.resolve()
    profile = d3.load(session)
    folder = Path("outputs") / datetime.now().strftime("scene_%Y%m%d_%H%M%S_%f")
    count = 6 if args.six else 8
    cap = args.capture
    if cap is None:
        pick.confirm(f"Покажите {count} крестиков, кубик и площадку. Снять кадр и прочитать позу без движения.")
        pick.optics(session)
        cap = pick.observe(session, folder.name, profile[1])
    marks = pick.register(cap, session, profile[0], args.capture is None, fresh_count=count, manual=args.manual)
    prepare(session, cap, folder, marks, profile, archive=args.capture is not None)
    print("Сцена", folder, "· проверка", folder / "review.png")
    if args.capture is None:
        pick.show(folder / "review.png")
        print("Проверьте белую линию выступов O, голубой контур руки и жёлтые контуры предметов.")
        print("Пары слева направо, расстояние от O в мм —", "40, 240, 140" if args.six else "40, 240, 0, 140")
        pick.confirm("Если наложение верно, сохранить привязку для MPlib, S и симуляции.")
        save = core.read(folder / "registration.json")
        if save["context"] != pick.mark_context(session, count):
            raise ValueError("Настройки изменились при просмотре")
        pick.save_marks(session, cap, marks, folder)
        print("Сохранено", session / "pick_marks.json")
    else:
        print("Проверка по архиву. Рабочая привязка без изменений.")
    print(f"Проверка в SIM — make inference CONFIG={folder}/scene.yaml")


if __name__ == "__main__":
    try:
        main()
    except (pick.Cancelled, EOFError, KeyboardInterrupt):
        raise SystemExit("Отмена. Рабочая привязка без изменений.") from None
