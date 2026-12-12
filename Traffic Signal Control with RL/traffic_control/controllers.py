"""Classical traffic signal baselines."""

class FixedTimeController:
    def __init__(self, green_seconds=30): self.green_seconds = green_seconds
    def act(self, env): return (env.step_count // self.green_seconds) % 2

class ActuatedController:
    """Serve the busier axis, preserving min/max green safety constraints."""
    def act(self, env):
        ns = int(env.queues[:2].sum()); ew = int(env.queues[2:].sum())
        # Environment enforces minimum green and maximum green.
        if env.green_age >= env.config.max_green: return 1 - env.phase
        if env.green_age >= env.config.min_green and ((env.phase == 0 and ew > ns) or (env.phase == 1 and ns > ew)):
            return 1 - env.phase
        return env.phase
