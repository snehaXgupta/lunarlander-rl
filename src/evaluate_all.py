import glob, os, re, csv
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO

N = 100
rows = []

for path in sorted(glob.glob("results/ppo_*.zip")):
    name = os.path.basename(path)[:-4]
    m = re.match(r"ppo_(.+?)(?:_s(\d+))?$", name)
    variant, seed = m.group(1), int(m.group(2) or 0)  # original ppo_baseline = seed 0

    model = PPO.load(path[:-4])
    env = gym.make("LunarLander-v3")
    scores, lengths = [], []
    for ep in range(N):
        obs, _ = env.reset(seed=1000 + ep)
        done, total, steps = False, 0.0, 0
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, r, te, tr, _ = env.step(int(a))
            total += r
            steps += 1
            done = te or tr
        scores.append(total)
        lengths.append(steps)

    scores = np.array(scores)
    row = [variant, seed, round(scores.mean(), 1), round(scores.std(), 1),
           round((scores >= 200).mean() * 100), round(np.mean(lengths))]
    rows.append(row)
    print(row)

with open("results/summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["variant", "seed", "mean", "std", "success_pct", "mean_length"])
    w.writerows(rows)

print("\nAverage across seeds:")
for v in ["baseline", "time_penalty", "hover_hack", "fixed"]:
    r = [x for x in rows if x[0] == v]
    if r:
        print(f"{v:13s} seeds={len(r)}  score={np.mean([x[2] for x in r]):.1f}  "
              f"success={np.mean([x[4] for x in r]):.0f}%  length={np.mean([x[5] for x in r]):.0f}")

print("Wrote results/summary.csv")