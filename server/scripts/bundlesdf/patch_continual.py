"""Runtime fixes: continual occlusion updates and geometry-only headless export.

Applied after patch_occ.py; separate Docker layer avoids recompiling extensions.
"""
import hashlib
import json
from pathlib import Path
import sys

BEFORE = """    if len(occ_masks_all)>0:
      if cfg_nerf['continual']:
        occ_masks = np.array(occ_masks)
      else:
        occ_masks = np.array(occ_masks_all)
    else:
      occ_masks = None"""

AFTER = """    # The continual branch cleared occ_masks_all above to save memory.
    # Current-update masks must not depend on that cleared history list.
    selected_occ_masks = occ_masks if cfg_nerf['continual'] else occ_masks_all
    if len(selected_occ_masks) != len(rgbs):
      raise RuntimeError('ScanForge: missing occlusion mask in SDF update')
    occ_masks = np.asarray(selected_occ_masks, dtype=np.uint8)"""

EXPORT_BEFORE = "  tracker.run_global_nerf(reader=reader, get_texture=True, tex_res=512)"
EXPORT_AFTER = "  tracker.run_global_nerf(reader=reader, get_texture=False, tex_res=512)"


def apply(root):
    from patch_occ import patched_text
    root = Path(root)
    path = root / 'bundlesdf.py'
    updated = patched_text(path.read_text(), BEFORE, AFTER)
    compile(updated, str(path), 'exec')
    entry = root / 'run_custom.py'
    entry_text = patched_text(entry.read_text(), EXPORT_BEFORE, EXPORT_AFTER)
    compile(entry_text, str(entry), 'exec')
    path.write_text(updated, encoding='utf-8', newline='\n')
    entry.write_text(entry_text, encoding='utf-8', newline='\n')
    manifest = root / 'scanforge_patch.json'
    metadata = json.loads(manifest.read_text())
    metadata['files']['bundlesdf.py'] = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata['files']['run_custom.py'] = hashlib.sha256(entry.read_bytes()).hexdigest()
    metadata['continual_patcher_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest.write_text(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    apply(sys.argv[1])
