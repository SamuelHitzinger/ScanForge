"""CPU Open3D sanity check independent of learned geometry."""
import json
import numpy as np
import open3d as o3d

K = o3d.camera.PinholeCameraIntrinsic(64, 64, 60., 60., 31.5, 31.5)
depth = np.ones((64, 64), np.float32)
rgb = np.full((64, 64, 3), 128, np.uint8)
rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(rgb), o3d.geometry.Image(depth),
        depth_scale=1., depth_trunc=3., convert_rgb_to_intensity=False)
volume = o3d.pipelines.integration.ScalableTSDFVolume(.02, .08, o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
volume.integrate(rgbd, K, np.eye(4))
mesh = volume.extract_triangle_mesh()
print(json.dumps({'open3d': o3d.__version__, 'numpy': np.__version__, 'rgbd_depth_max': float(np.asarray(rgbd.depth).max()),
                  'vertices': len(mesh.vertices), 'triangles': len(mesh.triangles)}))
assert len(mesh.triangles) > 0
