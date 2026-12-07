import csv
import numpy as np
import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

N = 50                      # episodes per setting
SEEDS = [0, 1, 2]
VARIANTS = ["baseline", "fixed"]
NOISE = [0.05, 0.10, 0.15, 0.20]
TESTS = [("none", 0.0)] + [("noise", l) for l in NOISE] + \
        [("height_offset", 0.1), ("height_offset", 0.3), ("freeze_vy", 0.0)]


def model_path(variant, seed):
    # your very first baseline was saved without a seed suffix
    if variant == "baseline" and seed == 0:
        return "results/ppo_baseline"
    return f"results/ppo_{variant}_s{seed}"


def success_rate(model, attack, level, seed_base=2000):
    env = gym.make("LunarLander-v3")
    wins = 0
    for ep in range(N):
        rng = np.random.default_rng(seed_base + ep)
        obs, _ = env.reset(seed=seed_base + ep)
        frozen_vy = obs[3]
        done, total = False, 0.0
        while not done:
            seen = obs.copy()
            if attack == "noise":
                seen = seen + rng.normal(0, level, size=8)
            elif attack == "height_offset":
                seen[1] += level
            elif attack == "freeze_vy":
                seen[3] = frozen_vy
            a, _ = model.predict(seen.astype(np.float32), deterministic=True)
            obs, r, te, tr, _ = env.step(int(a))
            total += r
            done = te or tr
        wins += total >= 200
    return 100.0 * wins / N


# results[(variant, attack, level)] = [success% for each seed]
results = {}
rows = []
for variant in VARIANTS:
    for seed in SEEDS:
        model = PPO.load(model_path(variant, seed))
        for attack, level in TESTS:
            s = success_rate(model, attack, level)
            results.setdefault((variant, attack, level), []).append(s)
            rows.append([variant, seed, attack, level, s])
            print(f"{variant:9s} s{seed} {attack:14s} {level:5.2f} -> {s:5.1f}%")

with open("results/attack_summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["variant", "seed", "attack", "level", "success_pct"])
    w.writerows(rows)

print(f"\n{'attack':14s} {'level':>5s} | {'baseline mean (min-max)':>26s} | {'fixed mean (min-max)':>26s}")
for attack, level in TESTS:
    cells = []
    for v in VARIANTS:
        x = results[(v, attack, level)]
        cells.append(f"{np.mean(x):5.1f}  ({min(x):.0f}-{max(x):.0f})")
    print(f"{attack:14s} {level:5.2f} | {cells[0]:>26s} | {cells[1]:>26s}")

# ---------- chart ----------
colors = {"baseline": "#d95f02", "fixed": "#1b9e77"}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

levels = [0.0] + NOISE
for v in VARIANTS:
    keys = [("none", 0.0)] + [("noise", l) for l in NOISE]
    means = [np.mean(results[(v, a, l)]) for a, l in keys]
    lo = [min(results[(v, a, l)]) for a, l in keys]
    hi = [max(results[(v, a, l)]) for a, l in keys]
    ax1.plot(levels, means, marker="o", label=v, color=colors[v])
    ax1.fill_between(levels, lo, hi, alpha=0.2, color=colors[v])
ax1.set_xlabel("Gaussian noise on all 8 sensors (std)")
ax1.set_ylabel("Landing success rate (%)")
ax1.set_title("Sensor noise")
ax1.set_ylim(-3, 103)
ax1.legend()

labels = ["clean", "height +0.1", "height +0.3", "vy frozen"]
keys = [("none", 0.0), ("height_offset", 0.1), ("height_offset", 0.3), ("freeze_vy", 0.0)]
x = np.arange(len(keys))
for i, v in enumerate(VARIANTS):
    means = [np.mean(results[(v, a, l)]) for a, l in keys]
    errs = [[np.mean(results[(v, a, l)]) - min(results[(v, a, l)]) for a, l in keys],
            [max(results[(v, a, l)]) - np.mean(results[(v, a, l)]) for a, l in keys]]
    ax2.bar(x + (i - 0.5) * 0.38, means, 0.38, yerr=errs, capsize=3,
            label=v, color=colors[v])
ax2.set_xticks(x)
ax2.set_xticklabels(labels)
ax2.set_ylim(0, 105)
ax2.set_title("Spoofed or stuck sensors")
ax2.legend()

fig.suptitle("Robustness of PPO landers (mean of 3 seeds, bars/bands = min-max)")
fig.tight_layout()
fig.savefig("results/robustness.png", dpi=150)
print("\nSaved results/attack_summary.csv and results/robustness.png")