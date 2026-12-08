"""Per-object defaults for pregrasp / grasp, picked with `-p object:=<name>`.

Each entry only sets parameter DEFAULTS; any of them can still be overridden
individually (e.g. `-p object:=pitcher -p standoff:=0.12`).

  tea_bag : orange 3D-printed handle of the tea bag, lying flat on the table.
            Gripped from above (wrist down, rolled 90 deg) across its neck,
            then carried with the wrist straightened for steep_tea.
  pitcher : 12 oz stainless milk pitcher (76 mm mouth, ~80 mm belly, 89 mm tall).
            Gripped from the side (wrist level, fingers closing along base x)
            around the body at mid-height (`grasp_depth` below the rim), and
            carried upright (no carry roll) for pour_milk. pregrasp cross-checks
            the head camera with the gripper camera and requires the
            gripper-camera refine (the head camera alone is ~8 cm off). Its handle must not point toward the
            robot or along base x (a finger would hit it): in the sim scene it
            points away from the robot.
"""

OBJECTS = {
    'tea_bag': {
        'topic': 'orange_block/position',   # yolo_world_localizer output
        'target_dz': 0.0,                   # published point -> object centre (m, up)
        'approach': 'top',
        'standoff': 0.08,                   # side approach only
        'obj_width': 0.014,                 # handle neck (sim, 1.75x CAD scale)
        'obj_height': 0.014,                # handle thickness, lying flat
        'grasp_depth': 0.007,               # grasp centre below the top (= mid-height)
        'insert_depth': 0.02,
        'gripper_open': 0.4,                # joint_gripper_finger_left before grasping
        'carry_wrist': True,                # straighten + roll the wrist for steeping
        'refine': True,                     # pregrasp re-aligns with the gripper camera
        'retract_after': True,              # grasp pulls the arm in: head cam sees the cup
    },
    'pitcher': {
        'topic': 'milk_pitcher/position',   # rim centre
        # geometry, not a tuning knob: the localizer reports the RIM centre, this
        # turns it into the body centre (half of 89 mm down). Must be negative.
        'target_dz': -0.0445,
        'approach': 'side',
        'standoff': 0.10,                   # fingertips ~6 cm clear of the wall
        'obj_width': 0.08,
        'obj_height': 0.089,
        # grasp centre below the rim: larger = lower. pregrasp arrives at this height
        # too (side_z is derived from it), and pour_milk's lip_h defaults to it.
        # Half the height = the middle of the body; only right with the gripper-camera
        # refine (the head camera alone puts the pitcher ~6.7 cm too low).
        'grasp_depth': 0.0445,
        'lift_height': 0.11,                # m to raise it after grasping (clear the table)
        'insert_depth': 0.0,                # fingertips (= grasp centre) on the axis
        # wider than the tea bag: 0.4 left the fingers too close to the 80 mm body
        # (real Stretch finger range is about -0.38 .. 1.09)
        'gripper_open': 1.0,
        'carry_wrist': False,               # keep it upright: don't spill
        'retract_after': True,              # arm in after lifting: head cam sees the cup
        'retract_down': 0.0,                # keep the lift up: the pitcher is held just above the table
        # pregrasp re-measures with the gripper camera, height included
        'refine': True,
        # head-camera error measured on the robot: ~8.3 cm (2.8, 3.9, 6.7 cm), more
        # than the default 0.08 m that would reject the correction
        'max_correction': 0.12,
        # no gripper-camera fix -> abort rather than grasp at the head-camera height
        # (with grasp_depth at mid-height, that would put the wrist into the table)
        'refine_required': True,
        # the gripper camera labels the pitcher reliably, the head camera often calls it
        # a paper cup (or the cup a pitcher): pregrasp checks the head position against
        # the gripper camera before moving, and the refine accepts corrections up to
        # this far (beyond max_correction) instead of rejecting them
        'cross_check': True,
        'refine_trust_max': 0.35,
    },
}


def object_preset(node):
    """Declare `object` on `node` and return its defaults dict."""
    name = node.declare_parameter('object', 'tea_bag').value
    if name not in OBJECTS:
        raise ValueError(f'object must be one of {list(OBJECTS)}, got {name!r}')
    return OBJECTS[name]
