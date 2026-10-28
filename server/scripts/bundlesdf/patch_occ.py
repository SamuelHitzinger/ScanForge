"""Fail-closed, idempotent patch for NVlabs/BundleSDF ffa67d4.

Each replacement embeds the expected upstream snippet for offline regression tests.
The setup checks the full upstream commit before this patch is applied. Explicit
occluders and uncertain/invalid pixels are unioned at the upstream exclusion API;
the original four-label distinctions remain in the adapter's input tree.
"""
from pathlib import Path
import argparse
import hashlib
import json

UPSTREAM_COMMIT = "ffa67d425240b5b76d2e387a7dd3d3735a7cf1a1"

# (relative path, expected upstream text, replacement). No fuzzy patching.
PATCHES = [
    ("run_custom.py", "  reader = YcbineoatReader(video_dir=video_dir, shorter_side=480)",
     "  reader = YcbineoatReader(video_dir=video_dir, downscale=1)"),
    ("run_custom.py",
     "    tracker.run(color, depth, K, id_str, mask=mask, occ_mask=None, pose_in_model=pose_in_model)",
     """    from scanforge_occ import load_exclusion
    occ_mask = load_exclusion(reader, i)
    mask[occ_mask > 0] = 0
    tracker.run(color, depth, K, id_str, mask=mask, occ_mask=occ_mask, pose_in_model=pose_in_model)
    if tracker.bundler._newframe._status == my_cpp.Frame.FAIL:
      tracker.on_finish()
      raise RuntimeError(f'ScanForge: tracking failed at {id_str}; refusing an unverified connection')"""),
    ("bundlesdf.py",
     "          # 'occ_mask': occ_mask.reshape(H,W),\n          # 'normal_map': np.array(frame._normal_map).copy(),\n          'occ_mask': None,",
     "          'occ_mask': np.asarray(occ_mask, dtype=np.uint8).reshape(H,W).copy(),"),
    ("bundlesdf.py",
     "        masks.append(reader.get_mask(id))",
     """        from scanforge_occ import load_exclusion
        exclusion = load_exclusion(reader, id)
        object_mask = reader.get_mask(id).copy()
        object_mask[exclusion > 0] = 0
        masks.append(object_mask)
        occ_masks.append(exclusion)"""),
    ("bundlesdf.py",
     "        masks.append(mask)\n\n    glcam_in_obs = cam_in_obs@glcam_in_cvcam",
     """        masks.append(mask)
        exclusion = cv2.imread(f'{self.debug_dir}/occ_mask/{frame_id}.png', -1)
        if exclusion is None or exclusion.shape != mask.shape:
          raise RuntimeError('ScanForge: missing saved occlusion mask in global refinement')
        masks[-1][exclusion > 0] = 0
        occ_masks.append(exclusion)

    glcam_in_obs = cam_in_obs@glcam_in_cvcam"""),
    ("bundlesdf.py",
     "    mesh.export(f'{self.debug_dir}/textured_mesh.obj')",
     """    mesh.export(f'{self.debug_dir}/textured_mesh.obj')
    # These are OpenCV camera-in-object matrices in the mesh's real-world gauge.
    import json
    with open(f'{self.debug_dir}/scanforge_refined.json', 'w') as stream:
      json.dump({'frames': [{'name': name, 'T_CO': np.linalg.inv(pose).reshape(-1).tolist()}
                            for name, pose in zip(frame_ids, optimized_cvcam_in_obs)]}, stream)"""),
    # Ensure online SDF and tracking use only known object pixels, including when
    # upstream expands the mask for free-space supervision. Unknown is never empty.
    ("nerf_runner.py",
     "    vs,us = np.where(mask>0)\n    cur_rays = rays[vs,us].reshape(-1,n)",
     "    mask[self.masks[frame_id].reshape(self.H,self.W) == 0] = 0\n    vs,us = np.where(mask>0)\n    cur_rays = rays[vs,us].reshape(-1,n)"),
    # Bounded memory defaults, not a claim of a measured 16-GB pass.
    ("run_custom.py", "  cfg_nerf['n_step'] = 2000", "  cfg_nerf['n_step'] = int(os.environ.get('SCANFORGE_REFINE_STEPS', '2000'))\n  cfg_nerf['N_rand'] = 512\n  cfg_nerf['netchunk'] = 65536\n  cfg_nerf['chunk'] = 65536"),
    ("run_custom.py", "  cfg_nerf['n_train_image'] = 500", "  cfg_nerf['n_train_image'] = 64"),
    ("run_custom.py", "  cfg_nerf['continual'] = True", "  cfg_nerf['continual'] = True\n  cfg_nerf['N_rand'] = 512\n  cfg_nerf['netchunk'] = 65536\n  cfg_nerf['chunk'] = 65536"),
]


def patched_text(text, old, new):
    if text.count(new) == 1 and text.count(old) == new.count(old):
        return text
    if text.count(old) != 1:
        raise ValueError(f"upstream drift: expected exactly one occurrence of {old[:90]!r}")
    return text.replace(old, new, 1)


def apply(root):
    root = Path(root)
    # Validate every hunk before touching any file.
    updated = {name: (root / name).read_text(encoding="utf-8") for name, _, _ in PATCHES}
    for name, old, new in PATCHES:
        updated[name] = patched_text(updated[name], old, new)
    for name, text in updated.items():
        compile(text, name, "exec")
    for name, text in updated.items():
        (root / name).write_text(text, encoding="utf-8", newline="\n")
    helper = Path(__file__).with_name("scanforge_occ.py").read_text(encoding="utf-8")
    (root / "scanforge_occ.py").write_text(helper, encoding="utf-8", newline="\n")
    hashes = {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in [*updated, "scanforge_occ.py"]}
    patcher_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (root / "scanforge_patch.json").write_text(json.dumps({"upstream_commit": UPSTREAM_COMMIT, "patcher_sha256": patcher_sha, "files": hashes}, indent=2))
    return hashes


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("upstream", type=Path)
    apply(parser.parse_args().upstream)
