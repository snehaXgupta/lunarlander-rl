import sys
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO

N = 50  # episodes per setting


def run(model, attack, level, seed_base=2000):
    env = gym.make("LunarLander-v3")
    scores = []
    for ep in range(N):
        rng = np.random.default_rng(seed_base + ep)
        obs, _ = env.reset(seed=seed_base + ep)
        done, total, frozen = False, 0.0, obs.copy()
        while not done:
            seen = obs.copy()
            if attack == "noise":
                seen = seen + rng.normal(0, level, size=8)
            elif attack == "height_offset":
                seen[1] += level            # spoofed height sensor
            elif attack == "freeze_vy":
                seen[3] = frozen[3]         # vertical speed sensor stuck
            a, _ = model.predict(seen.astype(np.float32), deterministic=True)
            obs, r, te, tr, _ = env.step(int(a))
            total += r
            done = te or tr
        scores.append(total)
    s = np.array(scores)
    return s.mean(), (s >= 200).mean() * 100


models = {
    "baseline": "results/ppo_baseline_s1",
    "fixed": "results/ppo_fixed_s1",
}
tests = [("none", 0)] + \
        [("noise", l) for l in (0.05, 0.1, 0.2)] + \
        [("height_offset", l) for l in (0.1, 0.3)] + \
        [("freeze_vy", 0)]

print(f"{'model':10s} {'attack':14s} {'level':>6s} {'mean':>7s} {'success%':>9s}")
for name, path in models.items():
    model = PPO.load(path)
    for attack, level in tests:
        m, s = run(model, attack, level)
        print(f"{name:10s} {attack:14s} {level:6.2f} {m:7.1f} {s:9.0f}")