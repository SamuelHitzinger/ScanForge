"""Route helpers copied next to run_custom.py by patch_route.py."""
import os

MEMORY_KEYS = (("N_rand", "SCANFORGE_N_RAND"), ("netchunk", "SCANFORGE_NETCHUNK"), ("chunk", "SCANFORGE_CHUNK"))


def memory_overrides(cfg_nerf):
    """Explicit ray/chunk sizes from the runner; unset keeps upstream's config.yml values."""
    for key, name in MEMORY_KEYS:
        value = os.environ.get(name)
        if value:
            cfg_nerf[key] = int(value)
    return cfg_nerf
