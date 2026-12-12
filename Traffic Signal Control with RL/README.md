# Intelligent Traffic Signal Control with Reinforcement Learning

A runnable, small-scale research project for learning and comparing traffic signal controllers. The first version uses a fast, reproducible queue-based intersection simulator, so it can be run without installing SUMO. Traffic physics and lane changes are outside this simulator's scope; the environment is intended for RL and controller experiments. Its interface is isolated so a SUMO/TraCI backend can be added later.

## implemented

- Four approach queues (north, south, east, west), stochastic arrivals, finite storage, and vehicle service.
- Two compatible phases (north/south and east/west), with minimum/maximum green and yellow clearance enforced by the environment.
- Normalized observations containing queue size, accumulated waiting, active phase, and green age.
- Queue, waiting, overflow/spillback, and switching penalties in the reward.
- Fixed-time and actuated baselines.
- PyTorch DQN, Double DQN, and PPO implementations.
- Seeded evaluation and CSV output with throughput, average wait, queues, and unfinished traffic.

## Setup

Python 3.10+ is recommended. From the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Compare classical baselines on the same random seeds:

```bash
python -m traffic_control.cli compare --episodes 5 --horizon 900
```

Train and evaluate a Double DQN policy:

```bash
python -m traffic_control.cli train --algorithm double-dqn --episodes 100 --output outputs/double_dqn.pt
python -m traffic_control.cli evaluate --algorithm double-dqn --model outputs/double_dqn.pt --episodes 5
```

Training prints each episode's return and rolling 10-episode mean. It refreshes `outputs/training_progress.svg` as it trains, saves the final policy as a model checkpoint, then runs a held-out seeded episode and writes `outputs/policy_rollout.gif`. Open the SVG during training to watch the reward curve update; open the GIF afterward to see the learned controller operate. Use `--plot-output` and `--gif-output` to change those paths, or `--no-gif` to skip animation generation.

Other training choices are `dqn` and `ppo`. Use `--seed` to make runs repeatable and `--output` to choose result paths. CSV files and checkpoints are written under `outputs/` by default.

For an interactive view of the baseline controllers, install the optional dashboard packages and launch it from the project root:

```bash
pip install streamlit pandas matplotlib
streamlit run traffic_control/dashboard.py
```

## Package layout

```text
traffic_control/
  env.py          simulation dynamics, observations, action safety, reward, metrics
  controllers.py  fixed-time and actuated baselines
  agents.py       DQN, Double DQN, PPO, and training loops
  runner.py       seeded evaluation and CSV summaries
  cli.py          command-line interface
configs/
  default.yaml    documented starting parameters
```

The environment follows the familiar `reset()` / `step()` shape without requiring Gymnasium. That keeps the core install lean and makes the simulator replaceable. The current scope is a single intersection; grid coordination, SUMO integration, richer flow patterns, and a dashboard are natural next milestones after validating the baseline experiments.
