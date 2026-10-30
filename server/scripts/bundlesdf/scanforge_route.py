"""Route helpers copied next to run_custom.py by patch_route.py."""
import os
import sys

MEMORY_KEYS = (("N_rand", "SCANFORGE_N_RAND"), ("netchunk", "SCANFORGE_NETCHUNK"), ("chunk", "SCANFORGE_CHUNK"))
# Printed (flushed) BEFORE each phase's setup, so allocations made while a phase sets up are
# attributed to it; upstream's own messages come after the setup ("Start training" follows the
# NerfRunner construction, "project train_images" the texture setup).
PHASE_MARKER = "SCANFORGE_PHASE"
PHASES = ("tracking", "global_refinement", "texturing")


def phase(name):
    if name not in PHASES:
        raise ValueError(f"unknown phase {name!r}")
    print(f"{PHASE_MARKER} {name}", flush=True)
    sys.stderr.flush()


def memory_overrides(cfg_nerf):
    """Explicit ray/chunk sizes from the runner; unset keeps upstream's config.yml values."""
    for key, name in MEMORY_KEYS:
        value = os.environ.get(name)
        if value:
            cfg_nerf[key] = int(value)
    return cfg_nerf
