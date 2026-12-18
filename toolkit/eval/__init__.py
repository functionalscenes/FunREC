"""Evaluation entry points, imported lazily.

Two tasks have optional dependencies: camera_pose needs evo and reconstruction needs pytorch3d
(both from ``bash install.sh --eval``). Each evaluator is imported on first access, so the other
tasks work without them.
"""

_MODULE_BY_NAME = {
    "evaluate_mean_iou": "seg_eval",
    "evaluate_part_masks": "seg_eval",
    "evaluate_camera_pose": "cam_pose_eval",
    "evaluate_articulation": "art_eval",
    "evaluate_geometry": "geometry_eval",
    "evaluate_part_pose": "part_pose_eval",
}

__all__ = list(_MODULE_BY_NAME)


def __getattr__(name):
    module_name = _MODULE_BY_NAME.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from importlib import import_module

    return getattr(import_module(f".{module_name}", __name__), name)


def __dir__():
    return sorted(__all__)
