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


# Temporal depth consistency for the global refinement (docs/BUNDLESDF-ROUTE.md, "Depth consistency").
# Upstream filters the depth BundleTrack tracks on (erode, bilateral, edge-normal test), but
# run_global_nerf trains the final SDF, seeds its octree and keep_supported from the RAW video
# depth. The phone's 256x192 LiDAR depth is upsampled to the inference grid, so silhouette and
# depth-discontinuity pixels carry depths between object and background ("flying pixels"); fused
# over keyframes they became spiky sheets on the real model. A keyframe depth pixel is checked
# against temporally close frames related by BundleTrack's online poses (only relative poses of
# nearby frames are used): supported when >= min_agree neighbours, in which the point moved by
# >= min_disp_px, see the object at the predicted depth and outnumber contradictions; contradicted
# when a neighbour sees clearly BEHIND it through a pixel that is not excluded (a free-space
# violation, Merrell et al. 2007); otherwise unknown, kept except in the edge band where mixed
# pixels live. Dropped pixels lose depth and object label and become exclusions (never free
# space), like 'unavailable' pixels; texturing keeps the unfiltered object masks (RGB is valid).
DEPTH_ENV = "SCANFORGE_DEPTH_CONSISTENCY"
DEPTH_MARKER = "SCANFORGE_DEPTH"
DEPTH_REPORT = "scanforge_depth_filter.json"
DEPTH_REJECTED = "scanforge_depth_rejected.npz"
DEPTH_DEFAULTS = {
    "tau_mm": 5.0, "tau_rel": 0.02,   # agreement: |d_n - z_pred| <= max(tau_mm, tau_rel * z)
    "offsets": [1, 2, 4, 8, 16],      # neighbours, in tracked frames before and after
    "min_agree": 2,
    "min_disp_px": 3.0,               # a neighbour counts only where the point moved this far in the image
    "pair_max_mm": 3.0,               # a pair whose interior residual median exceeds this is unreliable
    "pair_min_px": 200,               # ... as is one sharing fewer interior pixels
    "edge_px": 3, "jump_mm": 10.0,    # edge band: within edge_px of the silhouette or of a depth jump
    "min_kept_fraction": 0.3,         # below this the filter is not applied (and says so)
}


def implementation_digest(path=None):
    """sha256 of this helper's text with LF line ends: the host checks the image ran ITS filter code
    (a helper-only change without an image rebuild would otherwise run the old algorithm)."""
    import hashlib
    with open(path or __file__, encoding="utf-8") as stream:
        text = stream.read().replace("\r\n", "\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def depth_params(environ=None):
    """None (off, upstream behaviour; the default when unset) or the parameters given in DEPTH_ENV
    as a JSON object over DEPTH_DEFAULTS."""
    import json
    raw = (os.environ if environ is None else environ).get(DEPTH_ENV, "").strip()
    if raw in ("", "0", "off"):
        return None
    given = json.loads(raw)
    unknown = set(given) - set(DEPTH_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown depth consistency parameters {sorted(unknown)}")
    return {**DEPTH_DEFAULTS, **given}


def _edge_band(depth, mask, p):
    """Pixels within edge_px of the object silhouette or of a depth jump > jump_mm."""
    import cv2
    import numpy as np
    k3 = np.ones((3, 3), np.uint8)
    d = depth.astype(np.float32)
    lo = cv2.erode(np.where(d > 0, d, np.float32(1e6)), k3)
    band = ((d > 0) & (cv2.dilate(d, k3) - lo > p["jump_mm"] / 1000)) | ~mask
    r = int(p["edge_px"])
    if r > 0:
        band = cv2.dilate(band.astype(np.uint8), np.ones((2 * r + 1,) * 2, np.uint8)) > 0
    return band


def consistency_states(depth, mask, ob_in_cam, neighbours, K, p):
    """Votes for every object pixel with depth of one frame.

    depth (H, W) metres; mask (H, W) bool object without exclusions; ob_in_cam 4x4 (object ->
    camera); neighbours [(depth, mask, excluded, ob_in_cam)]. Returns
    (ys, xs, supported, contradicted, keep, pairs_used), the last four per pixel / count."""
    import cv2
    import numpy as np
    H, W = depth.shape
    ys, xs = np.nonzero(mask & (depth > 0))
    z = depth[ys, xs]
    K = np.asarray(K, float)
    X = np.linalg.inv(K) @ np.vstack([xs * z, ys * z, z])
    erode = np.ones((2 * int(p["edge_px"]) + 1,) * 2, np.uint8)
    inner = (cv2.erode(mask.astype(np.uint8), erode) > 0)[ys, xs]
    tau = np.maximum(p["tau_mm"] / 1000, p["tau_rel"] * z)
    agree = np.zeros(len(z), int)
    violate = np.zeros(len(z), int)
    used = 0
    for dn_map, mn, excl, T in neighbours:
        A = np.asarray(T, float) @ np.linalg.inv(np.asarray(ob_in_cam, float))
        Y = A[:3, :3] @ X + A[:3, 3:]
        zp = Y[2]
        front = zp > 1e-6
        safe = np.where(front, zp, 1.)
        uf = K[0, 0] * Y[0] / safe + K[0, 2]
        vf = K[1, 1] * Y[1] / safe + K[1, 2]
        u, v = np.round(uf).astype(int), np.round(vf).astype(int)
        i = np.nonzero(front & (u >= 0) & (u < W) & (v >= 0) & (v < H))[0]
        uu, vv = u[i], v[i]
        dn = dn_map[vv, uu]
        obj = mn[vv, uu] & (dn > 0)
        e = dn - zp[i]
        core = obj & inner[i] & (cv2.erode(mn.astype(np.uint8), erode) > 0)[vv, uu]
        # Pose reliability of this pair: on the object's interior, where depth is good, the two
        # frames must agree; otherwise the votes would measure pose error, not depth error.
        if core.sum() < p["pair_min_px"] or np.median(np.abs(e[core])) > p["pair_max_mm"] / 1000:
            continue
        used += 1
        # Nearly the same image position = the same upsampled sensor footprint: not independent.
        moved = np.hypot(uf[i] - xs[i], vf[i] - ys[i]) >= p["min_disp_px"]
        ag = obj & moved & (np.abs(e) <= tau[i])
        agree[i] += ag
        violate[i] += moved & ~ag & (dn > 0) & ~excl[vv, uu] & (e > tau[i])
    supported = (agree >= p["min_agree"]) & (agree > violate)
    contradicted = ~supported & (violate >= 1) & (violate >= agree)
    unknown = ~supported & ~contradicted
    if used < p["min_agree"]:
        # Too few reliable neighbours to support anything: no evidence, so the frame stays as it
        # is (only contradicted pixels go). Dropping its unknown edge band would erase clean
        # boundaries and thin parts on the frame's say-so alone.
        keep = ~contradicted
    else:
        keep = supported | (unknown & ~_edge_band(depth, mask, p)[ys, xs])
    return ys, xs, supported, contradicted, keep, used


def filter_refinement_depth(reader, frame_ids, depths, masks, occ_masks, debug_dir, environ=None):
    """Apply the consistency filter to the global refinement's keyframes (the lists are modified
    in place). Returns the unfiltered object masks for texturing, or None when nothing changed.
    Writes DEPTH_REPORT and, when applied, DEPTH_REJECTED (packed rejected-pixel masks per frame)."""
    import json
    from functools import lru_cache
    import numpy as np
    from scanforge_occ import load_exclusion
    p = depth_params(environ)
    if p is None or reader is None:
        print(f"{DEPTH_MARKER} off", flush=True)
        return None
    with open(os.path.join(debug_dir, "scanforge_track.json")) as stream:
        track = json.load(stream)
    failed = set(track.get("failed", []))
    tracked = [s for s in track["frames"]
               if s not in failed and os.path.exists(os.path.join(debug_dir, "ob_in_cam", f"{s}.txt"))]
    position = {s: k for k, s in enumerate(tracked)}

    @lru_cache(maxsize=48)
    def frame(s):
        idx = reader.id_strs.index(s)
        excl = load_exclusion(reader, idx) > 0
        mask = (reader.get_mask(idx) > 0) & ~excl
        pose = np.loadtxt(os.path.join(debug_dir, "ob_in_cam", f"{s}.txt")).reshape(4, 4)
        return np.asarray(reader.get_depth(idx), float), mask, excl, pose

    texture_masks = [np.array(m, copy=True) for m in masks]
    rejected, rows = {}, []
    totals = {"object_depth_px": 0, "kept_px": 0, "supported_px": 0, "contradicted_px": 0}
    for i in sorted(range(len(frame_ids)), key=lambda i: position.get(frame_ids[i], -1)):
        s = frame_ids[i]
        if s not in position:
            rows.append({"frame": s, "status": "no_tracking_pose"})
            continue
        k = position[s]
        near = [tracked[k + d] for off in p["offsets"] for d in (-off, off) if 0 <= k + d < len(tracked)]
        depth = np.asarray(depths[i], float)
        ys, xs, sup, con, keep, used = consistency_states(depth, np.asarray(masks[i]) > 0, frame(s)[3],
                                                          [frame(n) for n in near], reader.K, p)
        n = len(ys)
        drop = np.zeros(depth.shape, bool)
        drop[ys[~keep], xs[~keep]] = True
        rejected[s] = drop
        rows.append({"frame": s, "object_depth_px": n, "kept": round(float(keep.mean()) if n else 1., 4),
                     "low_evidence": used < p["min_agree"],
                     "supported": round(float(sup.mean()) if n else 0., 4),
                     "contradicted": round(float(con.mean()) if n else 0., 4),
                     "neighbours": len(near), "pairs_used": used})
        totals["object_depth_px"] += n
        totals["kept_px"] += int(keep.sum())
        totals["supported_px"] += int(sup.sum())
        totals["contradicted_px"] += int(con.sum())
    n = max(totals["object_depth_px"], 1)
    kept = totals["kept_px"] / n
    applied = kept >= p["min_kept_fraction"]
    report = {"status": "applied" if applied else "insufficient_evidence", "params": p,
              "implementation_sha256": implementation_digest(),
              "low_evidence_frames": sum(1 for r in rows if r.get("low_evidence")),
              "kept_fraction": round(kept, 4), "supported_fraction": round(totals["supported_px"] / n, 4),
              "contradicted_fraction": round(totals["contradicted_px"] / n, 4), **totals,
              "keyframes": len(frame_ids), "tracked_frames": len(tracked), "frames": rows}
    if applied:
        for i, s in enumerate(frame_ids):
            drop = rejected.get(s)
            if drop is None or not drop.any():
                continue
            depths[i] = np.where(drop, 0, depths[i])
            masks[i] = np.where(drop, 0, masks[i]).astype(np.asarray(masks[i]).dtype)
            occ_masks[i] = np.where(drop, 255, occ_masks[i]).astype(np.asarray(occ_masks[i]).dtype)
        if rejected:
            shape = next(iter(rejected.values())).shape
            np.savez_compressed(os.path.join(debug_dir, DEPTH_REJECTED), __shape__=np.array(shape),
                                **{s: np.packbits(m) for s, m in rejected.items()})
    with open(os.path.join(debug_dir, DEPTH_REPORT), "w") as stream:
        json.dump(report, stream)
    print(f"{DEPTH_MARKER} {report['status']} kept {kept:.3f} supported {report['supported_fraction']:.3f} "
          f"contradicted {report['contradicted_fraction']:.3f} over {len(frame_ids)} keyframes", flush=True)
    return texture_masks if applied else None


def restore_texture_masks(nerf, texture_masks):
    """Texturing projects the RGB of every object-mask pixel: give it the unfiltered masks back."""
    import numpy as np
    if texture_masks is None:
        return
    shape, dtype = np.asarray(nerf.masks).shape, np.asarray(nerf.masks).dtype
    nerf.masks = np.stack([np.asarray(m) for m in texture_masks]).reshape(shape).astype(dtype)
