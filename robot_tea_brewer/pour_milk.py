"""ROS 2 node: carry the (already gripped) milk pitcher to the cup and pour slowly.

Run after `pregrasp` / `grasp` with `-p object:=pitcher` (side grasp around the
body, wrist level, fingers closing along base x, pitcher upright). Then:
  1. (shared with steep_tea, see cup_task.CupTask) collects the cup position
     (`cup/position`) and goes over the cup: grasp centre `pour_height` above the
     rim and `pour_dx` beside the cup axis along base x, on the side the pitcher
     comes from (`pour_side:=auto`; or `front` / `back` = cup on the +x / -x side
     of the pitcher). The lift goes up before the base moves.
  2. pours: rolls the wrist in `pour_steps` steps over `pour_time` s up to
     `pour_angle`, tilting the pitcher's top toward the cup, holds `pour_hold` s,
     then turns it upright again over `return_time` s. Rolling about the arm axis
     keeps the grasp centre in place, so only the rim swings over the cup.
     `pour_roll_sign`: -1 means a NEGATIVE roll tilts the top toward base +x
     (checked in the sim model).
  3. (place_back, default on) puts the pitcher back where `grasp` picked it up
     (`grasp/grasped`, latched, published by grasp), `place_clearance` above that
     height, opens the gripper, pulls the arm `place_retreat` back and lifts
     `retreat_up`. Without that message it keeps holding the pitcher.

Geometry (defaults, 12 oz pitcher gripped 3 cm below the rim): at pour_angle
1.9 rad (~110 deg) the lip is ~4.5 cm below the grasp centre, so pour_height 0.09
leaves it ~4.5 cm above the rim. While tilting, the bottom edge on the cup side
first dips to ~7 cm below the grasp centre, still ~2 cm above the rim.
No refine by default: with the pitcher in the gripper the gripper camera mostly
sees the pitcher, not the cup (`-p refine:=true` to try anyway).

DRY RUN with `-p execute:=false`. Needs the base in navigation mode.
"""
import time

import numpy as np
from geometry_msgs.msg import PointStamped

from robot_tea_brewer.cup_task import CupTask
from robot_tea_brewer.grasp import GRIPPER
from robot_tea_brewer.stretch_motion import LATCHED, LIFT_RANGE, run_node

ROLL_RANGE = (-3.14, 3.14)


class PourMilk(CupTask):
    def __init__(self):
        super().__init__('pour_milk', refine=False)
        d = self.declare_parameter
        d('pour_side', 'auto')        # auto | front (cup at +x of the pitcher) | back
        d('pour_dx', 0.04)            # m, pitcher axis from the cup axis along base x
        d('pour_height', 0.09)        # m, grasp centre above the rim
        d('pour_angle', 1.9)          # rad of tilt (~110 deg)
        d('pour_steps', 8)
        d('pour_time', 8.0)           # s to tilt from upright to pour_angle (slow)
        d('pour_hold', 3.0)           # s at full tilt
        d('return_time', 3.0)         # s back to upright
        d('pour_roll_sign', -1.0)     # roll sign that tilts the top toward base +x
        d('place_back', True)
        d('grasped_topic', 'grasp/grasped')
        d('place_clearance', 0.015)   # m above the grasp height (lift settles a bit low)
        d('place_time', 3.0)          # s per place move
        d('gripper_open', 0.4)        # joint_gripper_finger_left, as in grasp
        d('place_retreat', 0.10)      # m to pull the arm back after letting go
        d('retreat_up', 0.05)         # m to raise the empty gripper afterwards
        if self.g('pour_side') not in ('auto', 'front', 'back'):
            raise ValueError(f"pour_side must be auto, front or back, got {self.g('pour_side')!r}")
        self.dir = 1.0                # +1: tilt toward base +x (cup in front of the pitcher)
        self.grasped = None
        self.create_subscription(PointStamped, self.g('grasped_topic'), self.on_grasped, LATCHED)
        self.start()

    def on_grasped(self, msg):
        self.grasped = (msg.header.frame_id,
                        np.array([msg.point.x, msg.point.y, msg.point.z]))

    def prepare(self, cup_fixed):
        side = self.g('pour_side')
        if side == 'auto':
            dx = self.motion.in_base(cup_fixed)[0] - self.motion.grasp_in_base()[0]
            self.dir = 1.0 if dx >= 0 else -1.0
        else:
            self.dir = 1.0 if side == 'front' else -1.0
        self.get_logger().info(
            f"Pouring toward base {'+' if self.dir > 0 else '-'}x "
            f'(pitcher {self.g("pour_dx")} m on the other side of the cup axis)')

    def cup_offset(self):
        return np.array([-self.dir * self.g('pour_dx'), 0.0, self.g('pour_height')])

    def dry_run_text(self):
        return (f'would hold the pitcher {np.round(self.cup_offset(), 3)} m from the rim '
                f'centre, tilt it {self.g("pour_angle"):.2f} rad over {self.g("pour_time")} s, '
                f'hold {self.g("pour_hold")} s'
                + (', then put it back.' if self.g('place_back') else '.'))

    def pour(self):
        g, m, log = self.g, self.motion, self.get_logger()
        roll0 = m.joints['joint_wrist_roll']
        full = roll0 + g('pour_roll_sign') * self.dir * g('pour_angle')
        if not ROLL_RANGE[0] <= full <= ROLL_RANGE[1]:
            raise RuntimeError(f'pour roll {full:.2f} outside {ROLL_RANGE} '
                               f'(start roll {roll0:.2f})')
        n = max(int(g('pour_steps')), 1)
        log.info(f'Pouring: roll {roll0:.2f} -> {full:.2f} in {n} steps over {g("pour_time")} s')
        for k in range(1, n + 1):
            m.move_joints(['joint_wrist_roll'], [roll0 + (full - roll0) * k / n],
                          secs=g('pour_time') / n)
        time.sleep(g('pour_hold'))
        log.info('Pouring done - turning the pitcher upright')
        m.move_joints(['joint_wrist_roll'], [roll0], secs=g('return_time'))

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
        # drive back along x at pour height (clear of the cup), lower, then extend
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
