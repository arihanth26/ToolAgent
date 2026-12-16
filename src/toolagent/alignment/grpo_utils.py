"""Reference implementation of GRPO group-relative advantages (mirrors TRL's ``scale_rewards="group"``).

Used by tests and the offline reward analysis to reason about learning signal before GPU runs:
rewards are grouped per prompt (``group_size`` consecutive completions); advantage = (r - mean_group) /
(std_group + eps). A group whose rewards are all equal yields zero advantage for every completion.
"""

from __future__ import annotations

import statistics


def group_advantages(rewards: list[float], group_size: int, eps: float = 1e-4) -> tuple[list[float], int]:
    if len(rewards) % group_size:
        raise ValueError("number of rewards must be a multiple of group_size")
    adv: list[float] = []
    zero_groups = 0
    for i in range(0, len(rewards), group_size):
        g = [float(x) for x in rewards[i : i + group_size]]
        mu, sd = statistics.mean(g), statistics.pstdev(g)
        if sd < 1e-12:
            zero_groups += 1
            adv.extend([0.0] * group_size)
        else:
            adv.extend((x - mu) / (sd + eps) for x in g)
    return adv, zero_groups
