"""Calibrated two-view LIBERO observations."""
from __future__ import annotations

import numpy as np

from .geometry import rgbd_to_pointcloud
from .proposal_input import prepare_proposal_input, filter_candidate_centers


def optical_images(rgb, depth, convention):
    """Convert robosuite observation arrays to top-left OpenCV pixel convention."""
    if convention not in {'opengl', 'opencv'}:
        raise ValueError(f'Unknown robosuite image convention: {convention}')
    rgb, depth = np.asarray(rgb), np.asarray(depth).squeeze(-1) if np.asarray(depth).ndim == 3 else np.asarray(depth)
    if convention == 'opengl':
        rgb, depth = rgb[::-1], depth[::-1]
    return np.ascontiguousarray(rgb), np.ascontiguousarray(depth)


def simulator_mask_geometry(env, *, robot=True, support=True):
    """Identify robot and support geometry from the current MuJoCo model. Robot descendants include
    the gripper and mount.
    """
    model = env.sim.model
    parents = np.asarray(model.body_parentid)
    body_of_geom = np.asarray(model.geom_bodyid)
    self_bodies = set()
    if robot:
        roots = [model.body_name2id(item.robot_model.root_body) for item in env.robots]
        if not roots or any(root <= 0 for root in roots):
            raise ValueError('Cannot identify robot root bodies; use robot_mask=none explicitly to opt out')
        for body_id in range(len(parents)):
            ancestor = body_id
            while ancestor > 0:
                if ancestor in roots:
                    self_bodies.add(body_id)
                    break
                ancestor = int(parents[ancestor])
        if not np.isin(body_of_geom, list(self_bodies)).any():
            raise ValueError('Robot roots have no geometry; cannot produce a self mask')
    table_bodies = []
    if support:
        table_names = {'table', 'coffee_table', 'living_room_table',
                       'living_room_table_col', 'study_table'}
        table_bodies = [model.body_name2id(name) for name in model.body_names if name in table_names]
        if not table_bodies:
            table_bodies = [model.body_name2id(name) for name in model.body_names if name == 'floor']
        if not table_bodies:
            raise ValueError('No supported arena table or floor body found; use support_mask=none or add an explicit mapping')
    self_ids = np.flatnonzero(np.isin(body_of_geom, list(self_bodies)))
    table_ids = np.flatnonzero(np.isin(body_of_geom, table_bodies))
    if support and not len(table_ids):
        raise ValueError('Supported arena support bodies have no direct geometry; add an explicit mapping or use support_mask=none')
    return {'robot_geom_ids': self_ids, 'support_geom_ids': table_ids,
            'robot_geom_names': [model.geom_id2name(int(i)) for i in self_ids],
            'support_geom_names': [model.geom_id2name(int(i)) for i in table_ids]}


def _decode_segmentation_rgb(rgb, scene):
    """Decode MuJoCo ID-color pixels into integer segmentation IDs."""
    rgb = np.asarray(rgb, dtype=np.int32)
    indices = rgb[..., 0] + rgb[..., 1] * 256 + rgb[..., 2] * 65536
    mapping = np.full((scene.ngeom + 1, 2), -1, dtype=np.int32)
    for i in range(scene.ngeom):
        geom = scene.geoms[i]
        if 0 <= geom.segid < scene.ngeom:
            mapping[geom.segid + 1] = (geom.objtype, geom.objid)
    indices[indices >= len(mapping)] = 0
    return mapping[indices]


def render_geometry_ids(sim, camera, resolution):
    """Render top-left geometry IDs aligned with the RGB-D images."""
    import mujoco
    try:
        segmentation = sim.render(camera_name=camera, width=resolution,
                                  height=resolution, segmentation=True)
    except OverflowError:
        from robosuite.utils.binding_utils import _MjSim_render_lock
        with _MjSim_render_lock:
            context = sim._render_context_offscreen
            encoded = context.read_pixels(resolution, resolution, segmentation=False)
            segmentation = _decode_segmentation_rgb(encoded, context.scn)
    segmentation = np.asarray(segmentation)
    if segmentation.shape != (resolution, resolution, 2):
        raise ValueError('Simulator must return [H,W,2] object type and ID segmentation')
    ids = np.where(segmentation[..., 0] == int(mujoco.mjtObj.mjOBJ_GEOM),
                   segmentation[..., 1], -1)
    return np.ascontiguousarray(ids[::-1], dtype=np.int32)


def _filter_proposals(candidates, source_xyz, eligible, max_distance):
    """Apply the nearest eligible surface heuristic to every aligned grasp row."""
    keep = filter_candidate_centers(candidates['grasps'][:, 13:16], source_xyz,
                                    eligible, max_distance=max_distance)
    return {key: value[keep] for key, value in candidates.items()}


def _proposal_arrays(result, world_T_camera, coordinate_frame):
    from .grasp import from_grasp_group
    if isinstance(result, dict):
        rows = result.get('grasps', result.get('grasp_group_array'))
        if rows is None:
            raise ValueError('Proposal dict requires grasps or grasp_group_array')
        local = result.get('grasp_local_features', result.get('local_features'))
        local_mask = result.get('grasp_local_mask', result.get('local_mask'))
        metadata = {name: result.get('grasp_' + name, result.get(name))
                    for name in ('geometry_valid', 'geometry_known', 'object_ids')}
    else:
        rows, local, local_mask = result, None, None
        metadata = {}
    if coordinate_frame not in {'camera', 'world'}:
        raise ValueError('Grasp coordinate frame must be camera or world')
    sample = from_grasp_group(rows, transform=world_T_camera if coordinate_frame == 'camera' else None,
                             local_features=local, local_mask=local_mask, **metadata)
    return {key: value.detach().cpu().numpy() for key, value in sample.items() if key != 'grasp_mask'}


def _merge_view_proposals(parts):
    """Concatenate world-frame candidates and their row-aligned features and camera IDs."""
    merged = {key: np.concatenate([part[key] for part in parts], axis=0)
              for key in ('grasps', 'grasp_view_ids')}
    for key, default, dtype in [('grasp_geometry_valid', False, bool),
                                ('grasp_geometry_known', False, bool),
                                ('grasp_object_ids', -1, np.int64)]:
        merged[key] = np.concatenate([part.get(key, np.full(len(part['grasps']), default, dtype=dtype))
                                      for part in parts], axis=0)
    available = [part['grasp_local_features'] for part in parts if 'grasp_local_features' in part]
    if available:
        widths = {features.shape[1] for features in available}
        if len(widths) != 1 or next(iter(widths)) < 1:
            raise ValueError('All views must use the same positive grasp local feature width')
        width = next(iter(widths))
        merged['grasp_local_features'] = np.concatenate([
            part.get('grasp_local_features', np.zeros((len(part['grasps']), width), dtype=np.float32))
            for part in parts], axis=0)
        merged['grasp_local_mask'] = np.concatenate([
            part.get('grasp_local_mask', np.zeros(len(part['grasps']), dtype=bool))
            for part in parts], axis=0)
    return merged


def _collect_view_proposals(views, camera_names, *, proposal_fn,
                            proposal_camera='robot0_eye_in_hand',
                            robot_mask='simulator', support_mask='simulator',
                            proposal_max_points=15000, candidate_max_distance=0.02,
                            object_instances='gsnet_geometry',
                            grouping_voxel_size=.005, grouping_connection_radius=.025,
                            grouping_min_points=20):
    """Generate frozen GSNet proposals in the wrist camera and group them in world coordinates."""
    from .proposal_views import resolve_proposal_view_ids
    view_ids = resolve_proposal_view_ids(camera_names, proposal_camera)
    selected_views = [views[index] for index in view_ids]
    point_object_ids = [np.full(len(view['dense']['point_xyz']), -1, np.int64) for view in selected_views]
    parts, diagnostics, foreground_clouds, foreground_masks = [], [], [], []
    for selected_index, (view_id, view) in enumerate(zip(view_ids, selected_views)):
        dense, transform = view['dense'], view['world_T_camera']
        robot = view['robot_points'] if robot_mask == 'simulator' else np.zeros(len(dense['point_xyz']), bool)
        support = view['support_points'] if support_mask == 'simulator' else np.zeros(len(dense['point_xyz']), bool)
        eligible = ~(robot | support)
        camera_xyz = ((dense['point_xyz'] - transform[:3, 3]) @ transform[:3, :3]).astype(np.float32)
        scene = prepare_proposal_input(camera_xyz, dense['point_rgb'],
            robot_mask=robot if robot_mask == 'simulator' else None,
            support_mask=support if support_mask == 'simulator' else None,
            max_points=proposal_max_points, require_robot_mask=robot_mask == 'simulator',
            object_ids=point_object_ids[selected_index],
            object_id_source='none')
        result = proposal_fn.predict_scene(scene) if scene.has_candidates else np.empty((0, 17), np.float32)
        candidates = _proposal_arrays(result, transform, 'camera')
        foreground = getattr(proposal_fn, 'last_foreground', None) if scene.has_candidates else None
        if scene.has_candidates and foreground is None:
            raise ValueError(f'{object_instances} requires proposal.last_foreground from the current view')
        xyz = np.asarray(foreground['xyz']) if foreground is not None else np.empty((0, 3), np.float32)
        mask = np.asarray(foreground['foreground_mask']) if foreground is not None else np.zeros(0, bool)
        if xyz.shape != (len(mask), 3) or mask.dtype != np.bool_ or not np.isfinite(xyz).all():
            raise ValueError('Proposal foreground XYZ/mask must be aligned finite [N,3] and bool [N]')
        foreground_clouds.append(xyz @ transform[:3, :3].T + transform[:3, 3])
        foreground_masks.append(mask)
        before = len(candidates['grasps'])
        candidates['grasp_view_ids'] = np.full(before, view_id, dtype=np.int64)
        candidates = _filter_proposals(candidates, dense['point_xyz'], eligible,
                                      candidate_max_distance)
        from .gsnet_proposal import associate_predicted_instances
        centers = (candidates['grasps'][:, 13:16] - transform[:3, 3]) @ transform[:3, :3]
        candidates['grasp_object_ids'] = associate_predicted_instances(centers, scene)
        parts.append(candidates)
        diagnostics.append({**scene.diagnostics, 'view_id': view_id,
            'camera': camera_names[view_id],
            'proposal_called': scene.has_candidates,
            'predicted_instance_candidates': int((candidates['grasp_object_ids'] >= 0).sum()),
            'proposal_checks': dict(getattr(proposal_fn, 'last_diagnostics', {})) if scene.has_candidates else {},
            'candidates_before_filter': before, 'candidates_after_filter': len(candidates['grasps']),
            'local_feature_rows_available': int(candidates.get('grasp_local_mask', np.empty(0, bool)).sum())})
    from dataclasses import replace
    from .instances import group_foreground_points
    groups = group_foreground_points(foreground_clouds, foreground_masks,
        voxel_size=grouping_voxel_size, connection_radius=grouping_connection_radius,
        min_points=grouping_min_points, proposal_backend='gsnet')
    for vi, part in enumerate(parts):
        # Match each center to a foreground group using points from its source view.
        context = replace(scene, scene_xyz=foreground_clouds[vi],
                          scene_object_ids=groups['point_object_ids'][vi],
                          object_id_source='gsnet_foreground_geometry')
        part['grasp_object_ids'] = associate_predicted_instances(part['grasps'][:, 13:16], context)
        diagnostics[vi]['object_id_source'] = 'gsnet_foreground_geometry'
        diagnostics[vi]['instance_stats'] = groups['stats']
        diagnostics[vi]['predicted_instance_candidates'] = int((part['grasp_object_ids'] >= 0).sum())
    return _merge_view_proposals(parts), diagnostics


def _combine_policy_clouds(views, max_points):
    """Sample each world-frame view independently and retain source pixel IDs."""
    per_view_limit = max_points // len(views)
    if per_view_limit < 1 or max_points % len(views):
        raise ValueError('max_points must be divisible by the number of views')
    clouds = []
    for view_id, view in enumerate(views):
        dense = view['dense']
        size = len(dense['point_xyz'])
        selected = np.linspace(0, size - 1, min(size, per_view_limit), dtype=np.int64)
        cloud = {key: value[selected] for key, value in dense.items()}
        cloud['point_view_ids'] = np.full(len(selected), view_id, dtype=np.int64)
        cloud['point_robot_mask'] = view['robot_points'][selected]
        cloud['point_support_mask'] = view['support_points'][selected]
        clouds.append(cloud)
    return {key: np.concatenate([cloud[key] for cloud in clouds], axis=0) for key in clouds[0]}


def _unproject_view(rgb, depth, intrinsics, world_T_camera):
    """Unproject valid depths and preserve the empty shape for a view without valid depth."""
    try:
        return rgbd_to_pointcloud(rgb, depth, intrinsics, world_T_camera,
                                 return_pixel_indices=True)
    except ValueError as exc:
        if str(exc) != 'No valid metric depth samples within the requested range':
            raise
        return {'point_xyz': np.empty((0, 3), dtype=np.float32),
                'point_rgb': np.empty((0, 3), dtype=np.float32),
                'point_pixel_rc': np.empty((0, 2), dtype=np.int64)}
