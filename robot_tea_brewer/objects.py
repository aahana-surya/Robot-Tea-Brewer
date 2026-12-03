"""Per-object defaults for pregrasp / grasp, picked with `-p object:=<name>`.

Each entry only sets parameter DEFAULTS; any of them can still be overridden
individually (e.g. `-p object:=pitcher -p standoff:=0.12`).

  tea_bag : orange 3D-printed handle of the tea bag, lying flat on the table.
            Gripped from above (wrist down, rolled 90 deg) across its neck,
            then carried with the wrist straightened for steep_tea.
  pitcher : 12 oz stainless milk pitcher (76 mm mouth, ~80 mm belly, 89 mm tall).
            Gripped from the side (wrist level, fingers closing along base x)
            around the body, `grasp_depth` below the rim, and carried upright
            (no carry roll) for pour_milk. Its handle must not point toward the
            robot or along base x (a finger would hit it): in the sim scene it
            points away from the robot.
"""

OBJECTS = {
    'tea_bag': {
        'topic': 'orange_block/position',   # yolo_world_localizer output
        'target_dz': 0.0,                   # published point -> object centre (m, up)
        'approach': 'top',
        'standoff': 0.08,                   # side approach only
        'side_z': 0.02,
        'obj_width': 0.014,                 # handle neck (sim, 1.75x CAD scale)
        'obj_height': 0.014,                # handle thickness, lying flat
        'grasp_depth': 0.007,               # grasp centre below the top (= mid-height)
        'insert_depth': 0.02,
        'carry_wrist': True,                # straighten + roll the wrist for steeping
    },
    'pitcher': {
        'topic': 'milk_pitcher/position',   # rim centre
        'target_dz': -0.0445,               # rim -> body centre (half of 89 mm)
        'approach': 'side',
        'standoff': 0.10,                   # fingertips ~6 cm clear of the wall
        'side_z': 0.015,                    # ~ grasp height (centre + 0.0445 - 0.03)
        'obj_width': 0.08,
        'obj_height': 0.089,
        'grasp_depth': 0.03,                # 3 cm below the rim, above the belly
        'insert_depth': 0.0,                # fingertips (= grasp centre) on the axis
        'carry_wrist': False,               # keep it upright: don't spill
    },
}


def object_preset(node):
    """Declare `object` on `node` and return its defaults dict."""
    name = node.declare_parameter('object', 'tea_bag').value
    if name not in OBJECTS:
        raise ValueError(f'object must be one of {list(OBJECTS)}, got {name!r}')
    return OBJECTS[name]
