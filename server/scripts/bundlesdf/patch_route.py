"""BundleSDF route patch (docs/BUNDLESDF-ROUTE.md R3-R5), applied after patch_occ.py and
patch_continual.py in a final Docker layer so the compiled layers stay cached.

Exact-snippet, fail-closed, idempotent (patch_occ.patched_text). Every replacement starts
from the text the two earlier patches produced. Behaviour is selected per run through
environment variables that runner.py sets from the input manifest; the defaults are
upstream's, and the classic contender's runner sets the previous ScanForge values:

  SCANFORGE_FAIL_POLICY  skip (upstream: a FAIL frame is forgotten, tracking continues) | raise
  SCANFORGE_TEXTURE      1 (upstream get_texture=True) | 0;  SCANFORGE_TEX_RES (512)
  SCANFORGE_FREE_SPACE   dilated (upstream dilated-mask free space, exclusions zeroed) | object_only
  SCANFORGE_N_TRAIN_IMAGE (upstream 500); SCANFORGE_N_RAND / _CHUNK / _NETCHUNK (unset = config.yml)
  SCANFORGE_KEYFRAME_MIN_ROT (unset = upstream 5 deg); SCANFORGE_ONLINE_DOWN_SCALE (unset = upstream 1):
      online-phase GPU memory grows with keyframes x pixels. A real hand-turned capture made 249
      keyframes by frame 887 and the online SDF worker died on the 16 GB card; the global
      refinement and texture keep upstream's full resolution either way.

Phase markers (``SCANFORGE_PHASE tracking|global_refinement|texturing``, flushed) are printed
before each phase's setup for the memory gate and the server's progress.
"""
import hashlib
import json
from pathlib import Path
import sys

# (relative path, expected text after patch_occ/patch_continual, replacement)
PATCHES = [
    # R3: upstream FAIL semantics. Record processed and failed ids for the native result.
    ("run_custom.py",
     "  for i in range(0,len(reader.color_files),args.stride):",
     "  scanforge_frames, scanforge_failed = [], []\n"
     "  for i in range(0,len(reader.color_files),args.stride):"),
    ("run_custom.py",
     """    tracker.run(color, depth, K, id_str, mask=mask, occ_mask=occ_mask, pose_in_model=pose_in_model)
    if tracker.bundler._newframe._status == my_cpp.Frame.FAIL:
      tracker.on_finish()
      raise RuntimeError(f'ScanForge: tracking failed at {id_str}; refusing an unverified connection')""",
     """    tracker.run(color, depth, K, id_str, mask=mask, occ_mask=occ_mask, pose_in_model=pose_in_model)
    scanforge_frames.append(id_str)
    if tracker.bundler._newframe._status == my_cpp.Frame.FAIL:
      scanforge_failed.append(id_str)
      # Upstream: the failed frame was forgotten; tracking continues from the last good frame.
      # A failed first frame leaves no reference frame, so nothing can continue.
      if len(scanforge_frames) == 1:
        tracker.on_finish()
        raise RuntimeError(f'ScanForge: tracking could not initialise on the first frame {id_str}')
      if os.environ.get('SCANFORGE_FAIL_POLICY', 'skip') == 'raise':
        tracker.on_finish()
        raise RuntimeError(f'ScanForge: tracking failed at {id_str}; refusing an unverified connection')"""),
    ("run_custom.py",
     "  tracker.on_finish()\n\n  run_one_video_global_nerf(out_folder=out_folder)",
     """  tracker.on_finish()
  import json
  with open(f'{out_folder}/scanforge_track.json', 'w') as stream:
    json.dump({'frames': scanforge_frames, 'failed': scanforge_failed}, stream)

  phase('global_refinement')
  run_one_video_global_nerf(out_folder=out_folder)"""),
    # Memory phases: explicit flushed markers BEFORE each phase's setup (scanforge_route.phase).
    ("run_custom.py",
     "  tracker = BundleSdf(cfg_track_dir=cfg_track_dir, cfg_nerf_dir=cfg_nerf_dir, start_nerf_keyframes=5, use_gui=use_gui)",
     "  from scanforge_route import phase\n  phase('tracking')\n"
     "  tracker = BundleSdf(cfg_track_dir=cfg_track_dir, cfg_nerf_dir=cfg_nerf_dir, start_nerf_keyframes=5, use_gui=use_gui)"),
    ("bundlesdf.py",
     "    if get_texture:\n      mesh = nerf.mesh_texture_from_train_images(",
     "    if get_texture:\n      from scanforge_route import phase\n      phase('texturing')\n"
     "      mesh = nerf.mesh_texture_from_train_images("),
    # R4: texture on by default (upstream), resolution selectable.
    ("run_custom.py",
     "  tracker.run_global_nerf(reader=reader, get_texture=False, tex_res=512)",
     "  tracker.run_global_nerf(reader=reader, get_texture=os.environ.get('SCANFORGE_TEXTURE', '1') == '1',\n"
     "                          tex_res=int(os.environ.get('SCANFORGE_TEX_RES', '512')))"),
    # R5: upstream training-image count and ray/chunk sizes unless explicitly overridden.
    ("run_custom.py", "  cfg_nerf['n_train_image'] = 64",
     "  cfg_nerf['n_train_image'] = int(os.environ.get('SCANFORGE_N_TRAIN_IMAGE', '500'))"),
    ("run_custom.py",
     "  cfg_nerf['continual'] = True\n  cfg_nerf['N_rand'] = 512\n  cfg_nerf['netchunk'] = 65536\n  cfg_nerf['chunk'] = 65536",
     "  cfg_nerf['continual'] = True\n  from scanforge_route import memory_overrides\n  memory_overrides(cfg_nerf)"),
    ("run_custom.py",
     "  cfg_nerf['n_step'] = int(os.environ.get('SCANFORGE_REFINE_STEPS', '2000'))\n"
     "  cfg_nerf['N_rand'] = 512\n  cfg_nerf['netchunk'] = 65536\n  cfg_nerf['chunk'] = 65536",
     "  cfg_nerf['n_step'] = int(os.environ.get('SCANFORGE_REFINE_STEPS', '2000'))\n"
     "  from scanforge_route import memory_overrides\n  memory_overrides(cfg_nerf)"),
    # R5: free space from upstream's dilated mask; exclusions are already zeroed after dilation.
    ("nerf_runner.py",
     "    mask[self.masks[frame_id].reshape(self.H,self.W) == 0] = 0\n    vs,us = np.where(mask>0)",
     "    if os.environ.get('SCANFORGE_FREE_SPACE', 'dilated') == 'object_only':\n"
     "      mask[self.masks[frame_id].reshape(self.H,self.W) == 0] = 0\n    vs,us = np.where(mask>0)"),
    # Online-phase memory (keyframe spacing, online SDF image scale); unset keeps upstream's values.
    ("run_custom.py", "  cfg_bundletrack['keyframe']['min_rot'] = 5",
     "  cfg_bundletrack['keyframe']['min_rot'] = float(os.environ.get('SCANFORGE_KEYFRAME_MIN_ROT') or 5)"),
    ("run_custom.py", "  cfg_nerf['mesh_resolution'] = 0.005\n  cfg_nerf['down_scale_ratio'] = 1",
     "  cfg_nerf['mesh_resolution'] = 0.005\n"
     "  cfg_nerf['down_scale_ratio'] = int(os.environ.get('SCANFORGE_ONLINE_DOWN_SCALE') or 1)"),
    # Refined poses in the mesh's gauge (upstream applies its frame-0 anchor to poses and mesh
    # from opposite sides; harmless only while the anchor offset is ~identity).
    ("bundlesdf.py", "    # These are OpenCV camera-in-object matrices in the mesh's real-world gauge.\n    import json\n    with open(f'{self.debug_dir}/scanforge_refined.json', 'w') as stream:\n      json.dump({'frames': [{'name': name, 'T_CO': np.linalg.inv(pose).reshape(-1).tolist()}\n                            for name, pose in zip(frame_ids, optimized_cvcam_in_obs)]}, stream)",
     "    # Upstream anchors frame 0 by RIGHT-multiplying the optimised cam_in_ob poses by `offset`\n    # (Utils.get_optimized_poses_in_real_world) but moves the mesh by `offset` from the LEFT\n    # (mesh_to_real_world); the two agree only while offset ~ identity. The camera->mesh pose\n    # is offset @ X @ F with X = pose @ inv(F) @ inv(offset), F = glcam_in_cvcam. Online\n    # tracking poses (pre-refinement gauge) map into the mesh's gauge as T_CO @ inv(offset).\n    import json\n    scanforge_offset = np.asarray(offset, dtype=float)\n    scanforge_F = np.asarray(glcam_in_cvcam, dtype=float)\n    scanforge_in_mesh = [scanforge_offset @ np.asarray(pose) @ np.linalg.inv(scanforge_F) @ np.linalg.inv(scanforge_offset) @ scanforge_F\n                         for pose in optimized_cvcam_in_obs]\n    with open(f'{self.debug_dir}/scanforge_refined.json', 'w') as stream:\n      json.dump({'offset': scanforge_offset.reshape(-1).tolist(), 'gauge': 'mesh',\n                 'frames': [{'name': name, 'T_CO': np.linalg.inv(pose).reshape(-1).tolist(),\n                             'upstream_T_CO': np.linalg.inv(raw).reshape(-1).tolist(),\n                             'initial_T_CO': np.linalg.inv(scanforge_offset @ np.asarray(init)).reshape(-1).tolist()}\n                            for name, pose, raw, init in zip(frame_ids, scanforge_in_mesh, optimized_cvcam_in_obs, cam_in_obs)]}, stream)"),
    # Upstream left a debugger breakpoint in the re-choose-reference branch; headless (no stdin)
    # it raises BdbQuit, so the branch upstream intends could never run.
    ("bundlesdf.py", "      found = False\n      pdb.set_trace()\n", "      found = False\n"),
    # Texture projection: upstream flattens texel (u, v) with row stride W-1 and decodes with %/
    # (W-1); uvs come from mesh UVs scaled to [0, W-1], so u == W-1 wraps into the next row and
    # at v == H-1 indexes past the image (a CUDA device-side assert, mesh dependent, seen in the
    # fast tier 2026-11-01). Clamp to the image and use stride W.
    ("nerf_runner.py",
     "      uvs = torch.round(uvs).long()\n      uvs_flat = uvs[:,1]*(W-1) + uvs[:,0]",
     "      uvs = torch.round(uvs).long()\n      uvs[:,0] = uvs[:,0].clamp(0, W-1)\n"
     "      uvs[:,1] = uvs[:,1].clamp(0, H-1)\n      uvs_flat = uvs[:,1]*W + uvs[:,0]"),
    ("nerf_runner.py",
     "      uvs_unique = torch.stack((uvs_flat_unique%(W-1), uvs_flat_unique//(W-1)), dim=-1).reshape(-1,2)",
     "      uvs_unique = torch.stack((uvs_flat_unique%W, uvs_flat_unique//W), dim=-1).reshape(-1,2)"),
    # Only the object goes on to texturing (scanforge_route.keep_supported): surface farther than
    # 15 mm from the object's own depth points and small islands are removed. Upstream keeps the
    # "largest" piece, which failed on a real capture (192,741 pieces left; unwrapping hung).
    ("bundlesdf.py",
     "    mesh = largest\n    mesh.export(f'{self.debug_dir}/mesh_cleaned.obj')",
     "    mesh = largest\n    from scanforge_route import keep_supported\n"
     "    mesh = keep_supported(mesh, pcd_normalized, self.cfg_nerf['sc_factor'])\n"
     "    mesh.export(f'{self.debug_dir}/mesh_cleaned.obj')"),
    # Temporal depth consistency (scanforge_route.filter_refinement_depth, off unless
    # SCANFORGE_DEPTH_CONSISTENCY is set): the global refinement reads the RAW video depth, whose
    # flying pixels at silhouettes/depth jumps fused into spiky sheets on a real capture. Applied
    # after the keyframes are loaded, before compute_scene_bounds (octree, keep_supported cloud)
    # and training; texturing gets the unfiltered object masks back.
    ("bundlesdf.py",
     "    glcam_in_obs = cam_in_obs@glcam_in_cvcam\n\n    self.cfg_nerf['sc_factor'] = None",
     "    from scanforge_route import filter_refinement_depth\n"
     "    scanforge_texture_masks = filter_refinement_depth(reader, frame_ids, depths, masks, occ_masks, self.debug_dir)\n"
     "    glcam_in_obs = cam_in_obs@glcam_in_cvcam\n\n    self.cfg_nerf['sc_factor'] = None"),
    ("bundlesdf.py",
     "      phase('texturing')\n      mesh = nerf.mesh_texture_from_train_images(",
     "      phase('texturing')\n      from scanforge_route import restore_texture_masks\n"
     "      restore_texture_masks(nerf, scanforge_texture_masks)\n"
     "      mesh = nerf.mesh_texture_from_train_images("),
    # R4: Trimesh 5 removed these methods; same operations through update_faces.
    ("nerf_runner.py",
     "    mesh.merge_vertices()\n    mesh.remove_duplicate_faces()\n    mesh = mesh.unwrap()",
     "    mesh.merge_vertices()\n    mesh.update_faces(mesh.unique_faces())\n    mesh = mesh.unwrap()"),
    ("Utils.py",
     "  mesh.remove_degenerate_faces()\n  mesh.remove_duplicate_faces()",
     "  mesh.update_faces(mesh.nondegenerate_faces())\n  mesh.update_faces(mesh.unique_faces())"),
]


def apply(root):
    from patch_occ import patched_text
    root = Path(root)
    names = list(dict.fromkeys(name for name, _, _ in PATCHES))
    updated = {name: (root / name).read_text(encoding="utf-8") for name in names}
    for name, old, new in PATCHES:
        updated[name] = patched_text(updated[name], old, new)
    for name, text in updated.items():
        compile(text, name, "exec")
    for name, text in updated.items():
        (root / name).write_text(text, encoding="utf-8", newline="\n")
    helper = Path(__file__).with_name("scanforge_route.py").read_text(encoding="utf-8")
    (root / "scanforge_route.py").write_text(helper, encoding="utf-8", newline="\n")
    manifest = root / "scanforge_patch.json"
    metadata = json.loads(manifest.read_text())
    for name in [*names, "scanforge_route.py"]:
        metadata["files"][name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
    metadata["route_patcher_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest.write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    apply(sys.argv[1])
