"""Evaluation helpers and report writing."""
import csv
from pathlib import Path
import numpy as np

def evaluate(env_factory, controller_factory, episodes=5, seeds=None):
    seeds = list(seeds if seeds is not None else range(episodes)); rows=[]
    for seed in seeds:
        env=env_factory(seed); obs,_=env.reset(seed=seed); done=False
        controller=controller_factory(env)
        while not done:
            action=controller.act(env) if hasattr(controller,'act') else controller(obs)
            obs,_,done,_,info=env.step(action)
        rows.append({"seed":seed, **env.metrics()})
    return rows

def save_results(rows, path):
    if not rows:
        raise ValueError("cannot summarize an empty result set")
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0].keys())); writer.writeheader(); writer.writerows(rows)
    numeric=[k for k, value in rows[0].items()
             if k != 'seed' and isinstance(value, (int, float, np.integer, np.floating))]
    return {k:{"mean":float(np.mean([r[k] for r in rows])),"std":float(np.std([r[k] for r in rows]))} for k in numeric}
