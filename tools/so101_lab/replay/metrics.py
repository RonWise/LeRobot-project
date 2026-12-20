"""Compare references and observations at the same pre-command frame index."""

from pathlib import Path
import csv
import numpy as np

from openreal2sim.learning.so101.contract import JOINTS
from openreal2sim.learning.so101.lab_deployment.core import write


def positions(b, q):
    # The laptop bundle does not include the simulator's diagnostic module.
    urdf = Path(__file__).with_name("so101.urdf")
    if urdf.exists():
        from .kinematics import tcp_positions
    else:
        from openreal2sim.learning.so101.diagnostics.kinematics import tcp_positions

        urdf = Path(__file__).resolve().parents[3] / "assets/robots/so101/so101.urdf"
    return 1000 * tcp_positions(b.model(q), urdf)


def compare(out, b, reference, samples):
    if not samples:
        return
    times, send, measured, sent = map(np.asarray, zip(*samples))
    ref = reference[: len(samples)]
    xyz, expected = positions(b, measured), positions(b, ref)
    e = xyz - expected
    with (out / "comparison.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["step", "read_s", "sent_s"]
            + [f"{s}_{k}_mm" for s in ["ref", "measured", "error"] for k in "xyz"]
            + [f"error_{j}" for j in JOINTS]
        )
        for i in range(len(ref)):
            writer.writerow(
                [
                    i,
                    times[i] - times[0],
                    send[i] - times[0],
                    *expected[i],
                    *xyz[i],
                    *e[i],
                    *(measured[i] - ref[i]),
                ]
            )
    report = dict(
        frames=len(ref),
        method="Measured pre-action sample vs same source index. Nominal FK of finger tips.",
        measured_hz=None if len(ref) < 2 else (len(ref) - 1) / (times[-1] - times[0]),
        mean_absolute_native_error=dict(zip(JOINTS, np.mean(abs(measured - ref), axis=0).tolist())),
        xyz_rmse_mm=float(np.sqrt((e**2).sum(1).mean())),
        reference_displacement_mm=(expected[-1] - expected[0]).tolist(),
        measured_displacement_mm=(xyz[-1] - xyz[0]).tolist(),
    )
    write(out / "summary.json", report)
    print(
        "FK RMS (mm)",
        round(report["xyz_rmse_mm"], 2),
        "measured XYZ change (mm)",
        np.round(xyz[-1] - xyz[0], 2),
    )
