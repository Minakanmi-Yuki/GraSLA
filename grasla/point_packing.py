"""Pack independent camera views into batched voxel grids for Utonia."""
from __future__ import annotations

import torch


def pack_utonia_views(xyz, valid, view_ids, rgb, normal, *, num_views,
                      coordinate_scale, grid_size):
    """Return packed points, view shifts, IDs, and counts in batch and camera order. Return None
    for an empty batch or when integer keys cannot represent the grid.
    """
    if (xyz.ndim != 3 or xyz.shape[-1] != 3 or valid.shape != xyz.shape[:2]
            or valid.dtype != torch.bool or view_ids.shape != valid.shape
            or rgb.shape != xyz.shape or normal.shape != xyz.shape):
        raise ValueError('Point packing expects [B,N,3] attributes and [B,N] masks/view IDs')
    if any(value.device != xyz.device for value in (valid, view_ids, rgb, normal)):
        raise ValueError('Point packing tensors must share one device')
    if (not xyz.is_floating_point() or type(num_views) is not int or num_views < 1
            or not isinstance(coordinate_scale, (int, float))
            or not isinstance(grid_size, (int, float)) or grid_size <= 0):
        return None
    groups = xyz.shape[0] * num_views
    keep = valid & (view_ids >= 0) & (view_ids < num_views)
    if view_ids.is_floating_point():
        keep = keep & (view_ids == view_ids.long())
    original = xyz[keep].float()
    if not len(original):
        return None
    view = (torch.arange(xyz.shape[0], device=xyz.device)[:, None] * num_views
            + view_ids.long())[keep]
    expanded_view = view[:, None].expand(-1, 3)
    low = original.new_full((groups, 3), float('inf'))
    high = original.new_full((groups, 3), -float('inf'))
    low.scatter_reduce_(0, expanded_view, original, reduce='amin', include_self=True)
    high.scatter_reduce_(0, expanded_view, original, reduce='amax', include_self=True)
    shifts_tensor = torch.stack(((low[:, 0] + high[:, 0]) / 2,
                                 (low[:, 1] + high[:, 1]) / 2,
                                 low[:, 2]), dim=-1)
    coord = (original - shifts_tensor[view]) * coordinate_scale
    floating_grid = torch.floor(coord / grid_size)
    # Reject coordinates outside the packed integer range.
    safe_cast = (torch.isfinite(floating_grid).all()
                 & (floating_grid >= -float(2**63)).all()
                 & (floating_grid < float(2**63)).all())
    grid = floating_grid.long()
    minima = torch.full((groups, 3), torch.iinfo(torch.long).max,
                        dtype=torch.long, device=xyz.device)
    minima.scatter_reduce_(0, expanded_view, grid, reduce='amin', include_self=True)
    grid = grid - minima[view]
    # Check that the complete grid fits a signed 64-bit key.
    metadata = torch.cat((grid.amin(0), grid.amax(0), safe_cast.long().reshape(1))).tolist()
    minimum, maximum, safe = metadata[:3], metadata[3:6], metadata[6]
    if not safe or any(value < 0 for value in minimum):
        return None
    size_x, size_y, size_z = (int(value) + 1 for value in maximum)
    if groups * size_x * size_y * size_z > 2**63:
        return None
    key = ((view * size_x + grid[:, 0]) * size_y + grid[:, 1]) * size_z + grid[:, 2]
    unique, inverse = torch.unique(key, sorted=True, return_inverse=True)
    first = torch.full((len(unique),), len(grid), dtype=torch.long, device=xyz.device)
    first.scatter_reduce_(0, inverse, torch.arange(len(grid), device=xyz.device),
                          reduce='amin', include_self=True)
    all_counts = torch.bincount(view[first], minlength=groups).tolist()
    active = [index for index, count in enumerate(all_counts) if count]
    counts = [int(all_counts[index]) for index in active]
    counts_tensor = torch.tensor(counts, device=xyz.device, dtype=torch.long)
    coordinates = coord[first]
    packed = {
        'coord': coordinates,
        'grid_coord': grid[first],
        'feat': torch.cat((coordinates, rgb[keep][first].float(),
                           normal[keep][first].float()), dim=-1),
        'offset': counts_tensor.cumsum(0),
        'batch': torch.repeat_interleave(torch.arange(len(active), device=xyz.device),
                                        counts_tensor, output_size=len(unique)),
    }
    return (packed, [shifts_tensor[index] for index in active],
            [divmod(index, num_views) for index in active], counts)
