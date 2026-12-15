"""Shared sampling loop. The caller owns its model, optimizer, gradients and checkpoints."""

from .config import TRAIN, scenario


def groups(env, policy, *, cases=TRAIN, size=6, before_episode=None, reward=None, transform=None):
    """Yield on-policy groups. Update parameters before asking for the next group."""
    if size < 2:
        raise ValueError("Group-relative updates need at least two episodes")
    kwargs = {} if reward is None else {"reward": reward}
    for name, distance in cases:
        metrics = []
        for j in range(size):
            if before_episode:
                before_episode(j)
            result = env.rollout(policy, scenario(name, distance), transform=transform, **kwargs)
            metrics.append(result.metrics)
        yield (name, distance), metrics
