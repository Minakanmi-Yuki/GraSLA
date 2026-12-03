"""Select proposal cameras from the policy camera views."""

DEFAULT_PROPOSAL_CAMERA = 'robot0_eye_in_hand'


def resolve_proposal_view_ids(camera_names, proposal_camera=DEFAULT_PROPOSAL_CAMERA):
    """Return the policy view index for each requested proposal camera."""
    if not isinstance(camera_names, (list, tuple)) or not camera_names:
        raise ValueError('Proposal selection requires an ordered nonempty camera list')
    if (any(not isinstance(name, str) or not name.strip() for name in camera_names)
            or len(set(camera_names)) != len(camera_names)):
        raise ValueError('Policy camera names must be unique nonempty strings')
    if not isinstance(proposal_camera, str) or not proposal_camera.strip():
        raise ValueError('Exactly one nonempty proposal camera must be configured')
    if proposal_camera not in camera_names:
        raise ValueError(f'Configured proposal camera {proposal_camera!r} is missing from policy cameras')
    return (camera_names.index(proposal_camera),)
