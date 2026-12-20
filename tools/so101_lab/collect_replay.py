"""Instrument the same LeRobot replay loop as pick. No recording threads own the USB bus."""
from contextlib import ExitStack, closing
import os
import signal
import time

import numpy as np

from openreal2sim.learning.so101.lab_deployment import core, runtime
from openreal2sim.learning.so101.lab_deployment.home_feedback import HomeSettleTimeout
from . import paired_data as data
from .camera_archive import archive
from .day3_mplib import cli
from .pick_home import check_pick_start
from .replay import cli as app
from .replay.player import GuardedReplay, run_official


def log_start(sink, b, stage, measured):
    """Keep the rejected readback too, before any check can cancel the transfer."""
    sink.emit("start_measurement", stage=stage, measured=measured,
              ticks=np.rint(b.mapping.encoder_ticks(measured)).astype(int).tolist())


class RecordedReplay(GuardedReplay):
    """Keep row, start, age, STOP and exact-write checks. Log tracking against SIM for analysis."""

    start_residual = None

    def track(self, measured, *, final=False):
        # The 1.5 degree diagnostic comparison to simulated dynamics
        # belongs to replay-real diagnose. Actual feedback is retained for every training row.
        if self.index:
            self.sink.emit("tracking", step=self.index, previous_goal_error=measured-self.samples[-1][3],
                           final=final)
        else:
            log_start(self.sink, self.b, "first_frame", measured)
            check_pick_start(measured, self.q[0], self.c, self.start_residual, "старт записи")

    def verify_final(self):
        if self.stop():
            raise core.StopRequested("STOP before terminal read")
        stamp = time.perf_counter()
        obs, times = runtime.camera_observation(self.robot, self.c)
        self.read_at = stamp
        measured = self.b.vector(obs)
        self.gate(measured)
        self.track(measured, final=True)
        self.video.capture(obs)
        self.sink.emit("camera_pair", step=self.index, camera_receive_s=times)
        self.sink.emit("terminal", step=self.index, read_s=stamp, measured=measured)


def held_start(robot, b, c, initial, sink, stop, recovery, residual=None, *, hold_ticks=None):
    def read(register):
        if stop():
            raise core.StopRequested("STOP")
        values = robot.bus.sync_read(register, normalize=False)
        if set(values) != set(b.names):
            raise ValueError("Incomplete register read")
        return np.array([values[k] for k in b.names])

    def match(q):
        log_start(sink, b, "bus", q)
        check_pick_start(q, initial, c, residual, "старт трека")

    if residual is not None and recovery:
        raise ValueError("Correction requires the measured stop pose")
    if np.all(read("Torque_Enable") == 0) and not recovery and residual is None:
        runtime.configure_hold(robot, c, sink, stop, verify=match, boundary=b)
    for reg, expected in (("Torque_Enable", 1), ("Operating_Mode", 0), ("Lock", 1)):
        if not np.all(read(reg) == expected):
            raise ValueError(f"Удержание не подтверждено, регистр {reg}")
    ticks = read("Goal_Position")
    if recovery and not np.array_equal(ticks, hold_ticks):
        raise ValueError("Цель удержания отличается от последней команды S")
    if residual is not None and not np.array_equal(ticks, residual[0].aim):
        raise ValueError("Изменилась цель HOME перед записью")
    goal = b.from_ticks(ticks)
    measured = b.from_ticks(read("Present_Position"))
    match(measured)
    if recovery and abs(measured[5]-goal[5]) > 1.:
        raise ValueError("Отклонение пустого захвата от удержания S превышает 1 п. п.")
    core.require_home(b, measured, dict(c, home_native=goal))
    robot._visit_armed = True
    sink.emit("start_hold", measured=measured, goal=goal)


def execute(folder, session, b, c, verified, verify, capture, recovery):
    _, dataset, states, actions = verified
    out = folder / data.REAL
    stopped = False

    def stop():
        return stopped or os.path.lexists(session / "STOP")

    def halt(*_):
        nonlocal stopped
        stopped = True

    with ExitStack() as stack:
        for sig in (signal.SIGTERM, signal.SIGHUP):
            stack.callback(signal.signal, sig, signal.signal(sig, halt))
        sink = stack.enter_context(closing(cli.sink_at(out / "telemetry.jsonl")))
        robot = runtime.make_robot(c, session, b)
        stack.enter_context(archive(robot.cameras, c, out))

        def start():
            if stop():
                raise core.StopRequested("STOP")
            runtime.connect(robot, armed=False, c=c, sink=sink, stop=stop)
            app.verify_optics(c, sink)
            obs = app.camera_observation(robot, c)
            log_start(sink, b, "camera", b.vector(obs))
            driver.start_residual = verify(obs)
            held_start(robot, b, c, states[0], sink, stop, recovery, driver.start_residual,
                       hold_ticks=core.read(folder/"source.json")["hold_ticks"] if recovery else None)

        driver = RecordedReplay(robot, b, c, states, actions, sink, stop, connect=start, video=capture)
        complete = False
        try:
            run_official(driver, dataset, offline=False)
            if stop():
                raise core.StopRequested("STOP")
            complete = True
        finally:
            # Successful replay leaves the last goal intact for the checked HOME alignment.
            runtime.cleanup(robot, not complete, sink, hold_config=c, verify_hold=True)
        if stop():
            raise core.StopRequested("STOP before HOME")


def replay(folder, session, b, c, verified, fresh, finish, recovery):
    from .pick import confirm
    out = folder / data.REAL
    capture = data.Capture(out, c, len(verified[3]))
    status = dict(state="PREPARING")
    try:
        with closing(capture):
            print("Захват пуст, контакта нет. Опора и кабель свободны, руки убраны, выключатель рядом.")
            if not recovery:
                print("Если удержание выключено, при старте оно включится. Обеспечьте опору.")
            confirm("Начать один перенос с записью обеих камер и возвратом в HOME.")
            verify = fresh()
            status["state"] = "RUNNING"
            core.write(out / "status.json", status)
            execute(folder, session, b, c, verified, verify, capture, recovery)
        status["state"] = "REPLAY_COMPLETE"
        try:
            status["home"] = finish(out)
        except HomeSettleTimeout as exc:
            # This timeout is specific to settling *after* the recorded terminal observation.
            # Keep the motion warning separate from the operator's assessment of the pick.
            if os.path.lexists(session / "STOP"):
                raise core.StopRequested("STOP after HOME") from exc
            if capture.index != capture.count + 1:
                raise ValueError("Нет полной записи переноса") from exc
            status["home"] = dict(state="UNCONFIRMED", error=repr(exc))
            print(f"Перенос записан. HOME не подтверждена. Проверьте удержание и опору. {exc}")
        except (ValueError, TimeoutError, ConnectionError) as exc:
            # Other failures remain diagnostic only, never start another motion.
            print(f"Доводка HOME остановлена. Проверьте удержание. {exc}")
            if not os.path.lexists(session / "STOP"):
                try:
                    data.publish_real(folder, capture, b, c["task"])
                    status["review_only"] = True
                except Exception as export_error:
                    status["export_error"] = repr(export_error)
            raise
        else:
            status["state"] = "COMPLETE"
    except BaseException as exc:
        status.update(state="STOPPED", error=repr(exc))
        raise
    finally:
        core.write(out / "status.json", dict(status, captured_observations=capture.index))
    return out, capture
