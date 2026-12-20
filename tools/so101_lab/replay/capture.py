"""Optional recording of motion. HF encodes the two streams only after cleanup."""

import tempfile
import numpy as np


class Capture:
    def __init__(self, out):
        self.file = tempfile.TemporaryFile(dir=out)

    def capture(self, obs):
        for cam in ("front", "wrist"):
            np.save(self.file, obs[cam], allow_pickle=False)

    def export(self, out, c, samples, task):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from openreal2sim.learning.so101.lab_deployment.runtime import features

        if not samples:
            return
        self.file.seek(0)
        data = LeRobotDataset.create(
            repo_id="local/replay_diagnostic",
            root=out / "lerobot",
            fps=c["fps"],
            features=features(c),
            robot_type="so_follower",
            use_videos=True,
            vcodec="libsvtav1",
            image_writer_threads=2,
        )
        try:
            for _, _, q, sent in samples:
                frame = {
                    "observation.state": q.astype(np.float32),
                    "action": sent.astype(np.float32),
                    "task": task,
                }
                for cam in ("front", "wrist"):
                    frame["observation.images." + cam] = np.load(self.file, allow_pickle=False)
                data.add_frame(frame)
            data.save_episode()
        finally:
            try:
                data.stop_image_writer()
            finally:
                data.finalize()

        from openreal2sim.learning.so101.lab_deployment.recording import check_episode
        check_episode(out, len(samples), replay=True)

    def close(self):
        self.file.close()
