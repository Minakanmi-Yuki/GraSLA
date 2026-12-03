"""Unproject calibrated RGB-D images into metric point clouds. Images use a top-left origin and
optical axes pointing right, down, and forward.
"""
import numpy as np


def rgbd_to_pointcloud(rgb, depth_metres, intrinsics, world_T_camera, *,
                       max_points=None, min_depth=0.01, max_depth=3.0,
                       return_pixel_indices=False):
    depth = np.asarray(depth_metres, dtype=np.float64)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    color = np.asarray(rgb)
    k = np.asarray(intrinsics, dtype=np.float64)
    pose = np.asarray(world_T_camera, dtype=np.float64)
    if depth.ndim != 2 or color.shape != (*depth.shape, 3):
        raise ValueError('Aligned RGB[H,W,3] and metric depth[H,W] are required')
    if k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError('Camera intrinsics must be finite 3x3 with positive focal lengths')
    if not np.allclose(k[2], [0, 0, 1]) or abs(np.linalg.det(k)) < 1e-10:
        raise ValueError('Invalid pinhole camera intrinsics')
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError('world_T_camera must be a finite 4x4 rigid transform')
    r = pose[:3, :3]
    if (not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(r), 1, atol=1e-5)):
        raise ValueError('world_T_camera must be SE(3), not a reflection or scaling')
    if min_depth < 0 or max_depth <= min_depth:
        raise ValueError('Depth bounds must satisfy 0 <= min_depth < max_depth')
    if max_points is not None and (not isinstance(max_points, int) or max_points < 1):
        raise ValueError('max_points must be a positive integer')
    uint8_color = color.dtype == np.uint8
    if not uint8_color and not np.issubdtype(color.dtype, np.floating):
        raise ValueError('RGB must be uint8 or floating point in [0,1]')
    if not uint8_color and (not np.isfinite(color).all() or (color < 0).any() or (color > 1).any()):
        raise ValueError('RGB floating values must lie in [0,1]')
    valid = np.isfinite(depth) & (depth > min_depth) & (depth < max_depth)
    row, col = np.nonzero(valid)
    if not len(row):
        raise ValueError('No valid metric depth samples within the requested range')
    if max_points is not None and len(row) > max_points:
        select = np.linspace(0, len(row) - 1, max_points, dtype=np.int64)
        row, col = row[select], col[select]
    pixels = np.stack([col, row, np.ones(len(row))], axis=-1)
    camera_xyz = (pixels @ np.linalg.inv(k).T) * depth[row, col, None]
    world_xyz = camera_xyz @ r.T + pose[:3, 3]
    # Convert RGB values for the retained depth pixels.
    point_rgb = color[row, col].astype(np.float32)
    if uint8_color:
        point_rgb /= 255.
    result = {'point_xyz': world_xyz.astype(np.float32),
              'point_rgb': point_rgb}
    if return_pixel_indices:
        # Row and column indices align the segmentation masks with the sampled points.
        result['point_pixel_rc'] = np.stack((row, col), axis=-1).astype(np.int64)
    return result
