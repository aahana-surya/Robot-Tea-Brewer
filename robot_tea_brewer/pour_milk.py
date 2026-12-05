"""ROS 2 node: carry the (already gripped) milk pitcher to the cup and pour slowly.

Run after `pregrasp` / `grasp` with `-p object:=pitcher` (side grasp around the
body, wrist level, fingers closing along base x, pitcher upright). Then:
  1. (shared with steep_tea, see cup_task.CupTask) collects the cup position
     (`cup/position`), adds `cup_correction` (base_link, see below) and brings
     the pitcher BESIDE the cup. It arrives
     `approach_up` higher (the lift goes up before the base moves, so the
     pitcher clears the cup) and then lowers.
     `pour_side`: `left` (default) = pitcher on the cup's +x side, i.e. on the
     LEFT of the cup as seen from the robot looking out along its arm (-y);
     `right` = -x side; `auto` = the side the pitcher comes from.
     (`front` / `back` are the old names: cup on the +x / -x side of the pitcher,
     i.e. `front` = right, `back` = left.)
     The pose is derived from where the lip should end up: at full tilt
     (`pour_angle`) the lip is `lip_dx` from the cup axis and `lip_height` above
     the rim. Nothing but the wrist moves during the pour, so this fixes how far
     beside the cup the pitcher can be: the further it tilts, the closer to the
     cup it has to start (at 2.4 rad the lip swings back past the pitcher axis).
  2. pours: rolls the wrist in one smooth move over `pour_time` s up to
     `pour_angle`, tilting the pitcher's top toward the cup, holds `pour_hold` s,
     then turns it upright again over `return_time` s. No base or lift motion.
     Before moving, the roll is checked so that no part of the pitcher comes
     within `clearance` of the cup (rim height inside the cup radius +
     clearance); a bad parameter set aborts before anything moves.
     `pour_roll_sign`: -1 means a NEGATIVE roll tilts the top toward base +x
     (checked in the sim model).
  3. (place_back, default on) raises `approach_up`, then puts the pitcher back
     where `grasp` picked it up (`grasp/grasped`, latched, published by grasp),
     `place_clearance` above that height, opens the gripper, pulls the arm
     `place_retreat` back and lifts `retreat_up`. Without that message it keeps
     holding the pitcher.

Geometry (pitcher in the u-z plane, u = horizontal toward the cup): the lip is
`lip_r` from the pitcher axis and `lip_h` above the grasp centre. Defaults
(2.0 rad, lip 2.5 cm from the cup axis, 5 cm above the rim): pitcher axis ~4.1 cm
from the cup axis, grasp centre ~10 cm above the rim; the lowest point of the
pitcher stays ~3 cm above the rim while it tilts.
cup_correction: on the real robot the head camera puts objects too far out, too
low and a bit back in x. In three pregrasp runs the gripper camera saw the
pitcher +[2.2..3.3, 3.6..4.2, 6.6..6.9] cm from the head estimate (base_link: x
forward, y toward the robot, z up); the default is their mean. The gripper
camera can't see the cup past the pitcher, so it's applied here instead
(`-p cup_correction:=[0.0,0.0,0.0]` to turn off, e.g. in the sim).
No refine by default: with the pitcher in the gripper the gripper camera mostly
sees the pitcher, not the cup (`-p refine:=true` to try anyway).

DRY RUN with `-p execute:=false` (prints the pose and runs the clearance check). Needs the base in navigation mode.
"""
import time

import numpy as np
from geometry_msgs.msg import PointStamped

from robot_tea_brewer.cup_task import CupTask
from robot_tea_brewer.grasp import GRIPPER
from robot_tea_brewer.objects import OBJECTS
from robot_tea_brewer.stretch_motion import LATCHED, LIFT_RANGE, run_node

ROLL_RANGE = (-2.9, 2.9)    # Stretch wrist roll is about +/-2.91 rad
SIDES = ('left', 'right', 'auto', 'front', 'back')


def rotate(u, z, th):
    """Tilt a point (u toward the cup, z up) about the origin, top toward +u."""
    c, s = np.cos(th), np.sin(th)
    return u * c + z * s, -u * s + z * c


def pour_pose(angle, lip_dx, lip_height, lip_r, lip_h):
    """Grasp-centre (u, z) from the rim centre so the lip ends at (-lip_dx, lip_height).

    u is measured toward the cup (the pitcher sits at negative u), z up from the rim.
    """
    du, dz = rotate(lip_r, lip_h, angle)           # lip relative to the grasp centre
    return -lip_dx - du, lip_height - dz


def min_clearance(path, lip_r, lip_h, body_r, height, cup_r):
    """Smallest height above the rim of any pitcher point inside the cup radius.

    `path` is a list of (tilt, grasp u, grasp z). The pitcher is a u-z rectangle:
    u in [-body_r, body_r] around its axis, from its rim (lip_h above the grasp)
    down `height`. Returns (clearance, index) or (inf, None) if nothing ever
    comes over the cup.
    """
    us = np.linspace(-body_r, body_r, 17)
    zs = np.linspace(lip_h - height, lip_h, 19)
    U, Z = np.meshgrid(us, zs)
    best, where = np.inf, None
    for k, (th, gu, gz) in enumerate(path):
        ru, rz = rotate(U, Z, th)
        pu, pz = gu + ru, gz + rz
        inside = np.abs(pu) < cup_r
        if inside.any():
            c = float(pz[inside].min())
            if c < best:
                best, where = c, k
    return best, where


class PourMilk(CupTask):
    def __init__(self):
        super().__init__('pour_milk', refine=False)
        d = self.declare_parameter
        p = OBJECTS['pitcher']
        d('cup_correction', [-0.03, -0.01, 0.0])   # m, base_link, added to the head estimate
        d('pour_side', 'left')        # left | right | auto | front | back (see docstring)
        d('approach_up', 0.05)        # m higher while driving past / away from the cup
        d('pour_angle', 2.0)          # rad of tilt (~115 deg); more = pitcher closer to the cup
        d('lip_dx', 0.025)            # m, lip from the cup axis at full tilt (pitcher side)
        d('lip_height', 0.15)         # m, lip above the rim at full tilt
        d('pour_time', 8.0)           # s to tilt from upright to pour_angle (slow)
        d('pour_hold', 3.0)           # s at full tilt
        d('return_time', 3.0)         # s back to upright
        d('pour_roll_sign', -1.0)     # roll sign that tilts the top toward base +x
        # pitcher / cup geometry (12 oz pitcher, sim paper cup)
        d('lip_r', 0.039)             # m, lip (rim edge toward the cup) from the pitcher axis
        d('lip_h', 0.035)             # m, rim above the grasp centre (grasp ~3.5 cm below it)
        d('pitcher_radius', 0.042)    # m, belly
        d('pitcher_height', p['obj_height'])
        d('cup_radius', 0.045)
        d('clearance', 0.01)          # m, minimum gap between pitcher and cup rim
        d('place_back', True)
        d('grasped_topic', 'grasp/grasped')
        d('place_clearance', 0.015)   # m above the grasp height (lift settles a bit low)
        d('place_time', 3.0)          # s per place move
        d('gripper_open', p['gripper_open'])   # as in grasp
        d('place_retreat', 0.10)      # m to pull the arm back after letting go
        d('retreat_up', 0.05)         # m to raise the empty gripper afterwards
        if self.g('pour_side') not in SIDES:
            raise ValueError(f"pour_side must be one of {SIDES}, got {self.g('pour_side')!r}")
        self.dir = -1.0               # +1: tilt toward base +x (pitcher on the cup's -x side)
        self.pose = (0.0, 0.0)       # grasp centre (u toward the cup, z) from the rim
        self.grasped = None
        self.create_subscription(PointStamped, self.g('grasped_topic'), self.on_grasped, LATCHED)
        self.start()

    def on_grasped(self, msg):
        self.grasped = (msg.header.frame_id,
                        np.array([msg.point.x, msg.point.y, msg.point.z]))

    def _run(self, cup_fixed):
        """Add cup_correction (base_link axes) to the head-camera cup estimate."""
        corr = np.asarray(self.g('cup_correction'), float)
        if np.any(corr):
            try:
                self.motion.wait_for_joints()
                _, R = self.motion.pose_in_fixed(fresh=True)
                fixed = R @ corr
                self.get_logger().info(
                    f'Cup correction {corr.round(3)} (base_link) = {fixed.round(3)} in '
                    f'{self.motion.fixed}: {np.round(cup_fixed, 3)} -> '
                    f'{np.round(cup_fixed + fixed, 3)}')
                cup_fixed = cup_fixed + fixed
            except Exception as e:
                self.get_logger().error(f'pour_milk aborted: cup correction failed: {e}')
                self.motion.stop()
                return
        super()._run(cup_fixed)

    # ---- geometry ----
    def offset(self, u, z):
        """base_link offset from the rim centre for grasp-centre (u toward cup, z)."""
        return np.array([self.dir * u, 0.0, z])

    def prepare(self, cup_fixed):
        g, log = self.g, self.get_logger()
        side = g('pour_side')
        if side == 'auto':
            dx = self.motion.in_base(cup_fixed)[0] - self.motion.grasp_in_base()[0]
            self.dir = 1.0 if dx >= 0 else -1.0
        else:
            # cup toward base +x of the pitcher <=> pitcher on the cup's -x (right) side
            self.dir = 1.0 if side in ('right', 'front') else -1.0
        log.info(f"Pitcher on the {'right (-x)' if self.dir > 0 else 'left (+x)'} side of "
                 f"the cup, pouring toward base {'+' if self.dir > 0 else '-'}x")
        self.pose = pour_pose(g('pour_angle'), g('lip_dx'), g('lip_height'),
                              g('lip_r'), g('lip_h'))
        u, z = self.pose
        log.info(f'Pitcher axis {-u:.3f} m from the cup axis, grasp centre {z:.3f} m '
                 f'above the rim')
        n = 24
        path = [(g('pour_angle') * k / n, u, z) for k in range(n + 1)]
        clear, k = min_clearance(path, g('lip_r'), g('lip_h'), g('pitcher_radius'),
                                 g('pitcher_height'), g('cup_radius') + g('clearance'))
        if k is not None and clear < g('clearance'):
            raise RuntimeError(
                f'pitcher would come {clear:.3f} m above the rim over the cup at tilt '
                f'{path[k][0]:.2f} rad (need {g("clearance")} m): raise lip_height')
        log.info(f'Clearance check ok (lowest pitcher point over the cup: {clear:.3f} m '
                 f'above the rim)')

    def cup_offset(self):
        return self.offset(*self.pose)

    def dry_run_text(self):
        return (f'would hold the pitcher {np.round(self.cup_offset(), 3)} m from the rim '
                f'centre, tilt it {self.g("pour_angle"):.2f} rad over '
                f'{self.g("pour_time")} s, hold {self.g("pour_hold")} s'
                + (', then put it back.' if self.g('place_back') else '.'))

    # ---- motion ----
    def go_over_cup(self, cup_fixed):
        """Arrive approach_up above the start pose (clear of the cup), then lower."""
        m = self.motion
        up = np.array([0.0, 0.0, self.g('approach_up')])
        m.go_to(cup_fixed, self.cup_offset() + up, wrist=m.wrist(), raise_before_drive=True)
        return m.go_to(cup_fixed, self.cup_offset(), wrist=m.wrist())

    def pour(self):
        g, m, log = self.g, self.motion, self.get_logger()
        roll0 = m.joints['joint_wrist_roll']
        full = roll0 + g('pour_roll_sign') * self.dir * g('pour_angle')
        if not ROLL_RANGE[0] <= full <= ROLL_RANGE[1]:
            raise RuntimeError(f'pour roll {full:.2f} outside {ROLL_RANGE} '
                               f'(start roll {roll0:.2f})')
        # one smooth move; the real driver takes its speed from the velocity, not
        # from the goal time
        speed = g('pour_angle') / max(g('pour_time'), 0.1)
        log.info(f'Pouring: roll {roll0:.2f} -> {full:.2f} at {speed:.2f} rad/s '
                 f'(~{g("pour_time")} s)')
        # no settle wait: the loaded roll can stop just short and creep (see grasp close)
        m.move_joints(['joint_wrist_roll'], [full], secs=g('pour_time'), velocities=[speed],
                      settle=False)
        time.sleep(g('pour_hold'))
        log.info('Pouring done - turning the pitcher upright')
        m.move_joints(['joint_wrist_roll'], [roll0], secs=g('return_time'),
                      velocities=[g('pour_angle') / max(g('return_time'), 0.1)])

    def place_back(self):
        g, m, log = self.g, self.motion, self.get_logger()
        if self.grasped is None:
            log.warn(f'No {g("grasped_topic")} from grasp - keeping the pitcher in the gripper.')
            return
        frame, spot = self.grasped
        if frame != m.fixed:
            log.warn(f'{g("grasped_topic")} is in {frame!r}, not {m.fixed!r} - not placing.')
            return
        log.info(f'Placing the pitcher back at {spot.round(3)} in {m.fixed}')
        # up first so the pitcher clears the cup if the way back passes over it
        m.move_joints(['joint_lift'],
                      [min(m.joints['joint_lift'] + g('approach_up'), LIFT_RANGE[1])],
                      secs=g('place_time'))
        m.go_to(spot, g('place_clearance'), wrist=m.wrist(), raise_before_drive=True)
        m.move_joints([GRIPPER], [g('gripper_open')], secs=g('place_time'))
        time.sleep(0.5)
        m.move_joints(['wrist_extension'],
                      [max(m.joints['wrist_extension'] - g('place_retreat'), 0.0)],
                      secs=g('place_time'))
        m.move_joints(['joint_lift'],
                      [min(m.joints['joint_lift'] + g('retreat_up'), LIFT_RANGE[1])],
                      secs=g('place_time'))
        log.info('DONE: pitcher back on the table.')

    def at_cup(self, cup_fixed):
        self.pour()
        if self.g('place_back'):
            self.place_back()


def main(args=None):
    run_node(PourMilk, args)


if __name__ == '__main__':
    main()
