import tempfile
import unittest
from pathlib import Path

from traffic_control.env import EnvConfig, TrafficEnv
from traffic_control.visualization import save_rollout_gif, save_training_plot


class FixedAgent:
    def act(self, observation):
        return 0


class VisualizationTests(unittest.TestCase):
    def test_training_plot_is_written(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "progress.svg"
            save_training_plot([-10, -8, -6], path, [2.0, 1.0])
            self.assertIn("<svg", path.read_text(encoding="utf-8"))

    def test_policy_rollout_writes_animated_gif(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "rollout.gif"
            count = save_rollout_gif(FixedAgent(), TrafficEnv(EnvConfig(horizon=4), seed=1), path)
            data = path.read_bytes()
            self.assertEqual(data[:6], b"GIF89a")
            self.assertEqual(data[-1:], b";")
            self.assertGreater(count, 0)
            self.assertGreater(path.stat().st_size, 100)


if __name__ == "__main__":
    unittest.main()
