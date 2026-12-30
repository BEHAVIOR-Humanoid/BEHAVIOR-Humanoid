"""One 50 Hz control tick with position targets equal to the current pose."""
import behavior_humanoid as bh

with bh.make("tap_beer", seed=0) as env:
    obs, reset_info = env.reset()
    print(reset_info["goal_steps"])
    targets = {name: obs[name + "_pos"] for name in env.action_space.spaces}
    obs, reward, terminated, truncated, info = env.step(targets)
    print(info)
