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


SUPPORT_MARKER = "SCANFORGE_SUPPORT"


def keep_supported(mesh, cloud, sc_factor):
    """Only the object's surface goes on to texturing: faces whose vertices all lie within
    SCANFORGE_SUPPORT_RADIUS_MM (default 15 mm) of the object's own depth points (``cloud``:
    upstream's normalised object point cloud, from masked depth, biggest cluster), then islands
    smaller than SCANFORGE_MIN_ISLAND_FRACTION (default 2 %) of the largest piece are dropped.

    The neural SDF is only constrained near observed object depth; elsewhere in its bounding cube it
    can cross zero anywhere. On a real capture that left 669k faces in 192,741 pieces filling the
    cube, and texture unwrapping never finished. Mesh and cloud are in upstream's normalised space
    (metres x sc_factor). Returns the input mesh when nothing would remain."""
    import numpy as np
    import trimesh
    from scipy.spatial import cKDTree
    points = np.asarray(cloud.points if hasattr(cloud, "points") else cloud, dtype=float)
    radius = float(os.environ.get("SCANFORGE_SUPPORT_RADIUS_MM") or 15) / 1000 * float(sc_factor)
    min_island = float(os.environ.get("SCANFORGE_MIN_ISLAND_FRACTION") or .02)
    before = (len(mesh.faces), len(mesh.vertices))
    if len(points) == 0 or len(mesh.faces) == 0:
        return mesh
    near = cKDTree(points).query(np.asarray(mesh.vertices), k=1, distance_upper_bound=radius)[0] <= radius
    faces = np.asarray(mesh.faces)[near[np.asarray(mesh.faces)].all(axis=1)]
    if len(faces) == 0:
        print(f"{SUPPORT_MARKER} nothing within {radius / sc_factor * 1000:.0f} mm of the object points; mesh kept",
              flush=True)
        return mesh
    kept = trimesh.Trimesh(np.asarray(mesh.vertices), faces, process=False)
    kept.remove_unreferenced_vertices()
    labels = trimesh.graph.connected_component_labels(kept.face_adjacency, node_count=len(kept.faces))
    sizes = np.bincount(labels)
    keep = sizes >= min_island * sizes.max()
    kept.update_faces(keep[labels])
    kept.remove_unreferenced_vertices()
    print(f"{SUPPORT_MARKER} faces {before[0]} -> {len(kept.faces)}, pieces {len(sizes)} -> {int(keep.sum())}, "
          f"radius {radius / sc_factor * 1000:.0f} mm", flush=True)
    return kept
