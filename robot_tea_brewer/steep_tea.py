"""ROS 2 node: carry the (already gripped) tea bag over the cup and steep it.

Reads the cup position from `cup/position` (yolo_world_localizer, centre of the
cup axis at the rim), adds `cup_correction` (base_link, default [0.02, -0.04, 0.0] m:
the real head camera's error; `-p cup_correction:=[0.0,0.0,0.0]` in the sim, which
tools/run_pipeline.sh does unless --real), then:
  1. goes above the cup, arriving `approach_up` higher than the steeping height
     (lift raised before the base moves, so the bag clears the table and the
     rim) and then lowering to it (the wrist is left as `grasp` set it: straight
     and rolled, see its `carry_*` parameters),
  1b. (refine, default OFF; `-p refine:=true`) re-measures the cup with the GRIPPER camera, which is
     now close to it, and moves again with that position. Needs a second
     localizer instance:
       ros2 run robot_tea_brewer yolo_world_localizer --ros-args \
           -r __ns:=/gripper -p camera:=gripper
     If the gripper camera reports nothing within `refine_timeout`, or a position
     more than `max_correction` from the head estimate, the head-camera position
     is kept. (With a straight wrist the gripper camera may not see the cup; then the
     head position is used.)
  2. dips the bag into the cup and back out `dips` times (lift joint only),
     pausing `dwell` s at the bottom of each dip.
  3. (release, default on) leaves the bag in the cup with the handle OUTSIDE it:
     a. lowers the bag back into the cup (`release_depth`),
     b. slowly moves the handle sideways until it is `release_margin` beyond the
        rim (`release_side`: `near` = retract the arm toward the robot, so the
        gripper itself never passes over the cup; `front` / `back` = drive the
        base along +x / -x); the string drapes over the rim,
     c. lowers the handle to `release_height` above the rim, next to the cup,
     d. opens the gripper slowly (`release_open_time`) so the handle drops
        outside the cup and hangs against its outer wall,
     e. raises the empty gripper `retreat_up` straight up.
  4. (end_retract, default on) retracts the arm to `end_retract_to` and lowers
     the lift `end_down` at the same time, so the arm is out of the head camera's
     view for the milk phase's scan.

Height bookkeeping: the grasp center is placed `bag_drop + clearance` above the
rim, i.e. the BOTTOM of the hanging bag sits `clearance` above the rim. Each dip
lowers the lift by `dip_depth` (so the bag ends `dip_depth - clearance` below the
rim; keep that less than the cup depth).

DRY RUN with `-p execute:=false`. Needs the base in navigation mode.
Steps 1 / 1b are shared with pour_milk (cup_task.CupTask).
"""
import time

import numpy as np

from robot_tea_brewer.cup_task import CupTask
from robot_tea_brewer.grasp import GRIPPER
from robot_tea_brewer.objects import OBJECTS
from robot_tea_brewer.stretch_motion import EXT_RANGE, LIFT_RANGE, run_node


class SteepTea(CupTask):
    def __init__(self):
        super().__init__('steep_tea', refine=False, cup_correction=(0.02, -0.04, 0.0))
        d = self.declare_parameter
        d('bag_drop', 0.12)       # m from grasp center down to the bottom of the bag
        d('clearance', 0.10)      # m, bag bottom above the rim while travelling
        d('approach_up', 0.08)    # m higher while arriving over the cup, then lowered
        d('dip_depth', 0.07)      # m the lift lowers per dip
        d('dips', 3)
        d('dip_time', 1.5)        # s per down / up move
        d('dwell', 1.0)           # s at the bottom of each dip
        # release: leave the bag in the cup with the handle hanging outside it
        d('release', True)
        d('release_side', 'near')     # near (retract arm) | front / back (drive base +x / -x)
        d('cup_radius', 0.045)        # m, rim radius
        d('release_margin', 0.025)    # m, handle beyond the rim when released
        d('release_depth', 0.07)      # m the lift lowers to put the bag back in the cup
        d('release_height', 0.05)     # m, grasp centre above the rim when opening
        d('release_time', 4.0)        # s per (slow) release move
        d('release_open_time', 2.0)   # s to open the gripper
        d('release_settle', 1.0)      # s to wait after opening, before moving away
        d('gripper_open', OBJECTS['tea_bag']['gripper_open'])   # as in grasp
        d('retreat_up', 0.08)         # m to raise the empty gripper afterwards
        d('end_retract', True)        # arm in + lift down at the very end
        d('end_retract_to', 0.0)      # m wrist_extension
        d('end_down', 0.1)           # m to lower the lift while retracting
        g = self.g
        self.hover = g('bag_drop') + g('clearance')
        self.dip_depth, self.dips = g('dip_depth'), g('dips')
        self.dip_time, self.dwell = g('dip_time'), g('dwell')
        self.release = g('release')
        self.release_side = g('release_side')
        if self.release_side not in ('near', 'front', 'back'):
            raise ValueError('release_side must be near, front or back, '
                             f'got {self.release_side!r}')
        self.start()

    def cup_offset(self):
        return self.hover     # straight above the rim

    def go_over_cup(self, cup_fixed):
        """Arrive `approach_up` above the hover height (bag clear of the rim), then lower."""
        m = self.motion
        m.go_to(cup_fixed, self.hover + self.g('approach_up'), wrist=m.wrist(),
                raise_before_drive=True)
        return m.go_to(cup_fixed, self.hover, wrist=m.wrist())

    def steep(self):
        m = self.motion
        top = m.joints['joint_lift']
        bottom = top - self.dip_depth
        if bottom < LIFT_RANGE[0]:
            raise RuntimeError(f'dip bottom {bottom:.3f} below lift range {LIFT_RANGE}')
        for i in range(self.dips):
            self.get_logger().info(f'Dip {i + 1}/{self.dips}')
            m.move_joints(['joint_lift'], [bottom], secs=self.dip_time)
            time.sleep(self.dwell)
            m.move_joints(['joint_lift'], [top], secs=self.dip_time)

    def release_offset(self):
        """Grasp-centre goal relative to the rim centre (base_link) for the release."""
        g = self.g
        out = g('cup_radius') + g('release_margin')
        if self.release_side == 'near':
            side = -out * np.asarray(self.motion.arm_axis, float)   # toward the robot
        else:
            side = np.array([out if self.release_side == 'front' else -out, 0.0, 0.0])
        return side + np.array([0.0, 0.0, g('release_height')])

    def release_bag(self, cup_fixed):
        """Put the bag back in the cup, move the handle past the rim and let go."""
        g = self.g
        m, log = self.motion, self.get_logger()
        secs = g('release_time')
        # a. bag back into the cup
        lift_in = m.joints['joint_lift'] - g('release_depth')
        if lift_in < LIFT_RANGE[0]:
            raise RuntimeError(f'release lift {lift_in:.3f} below lift range {LIFT_RANGE}')
        log.info('Release: lowering the bag into the cup')
        m.move_joints(['joint_lift'], [lift_in], secs=secs)
        time.sleep(self.dwell)

        offset = self.release_offset()
        p = m.plan_to(cup_fixed, offset)
        log.info(f'Release plan (handle {offset[:2].round(3)} m from the cup axis): {p}')
        if p['warnings']:
            raise RuntimeError('; '.join(p['warnings']))
        # never drag the handle across the rim: if the release height is above the
        # current one, go up first
        if p['lift_target'] > m.joints['joint_lift']:
            m.move_joints(['joint_lift'], [p['lift_target']], secs=secs)
        # b. handle sideways past the rim (slowly; the string drapes over the rim)
        log.info(f'Release: moving the handle {self.release_side} past the rim')
        if self.release_side == 'near':
            m.move_joints(['wrist_extension'], [p['ext_target']], secs=secs)
        else:
            m.drive(p['base_dx'])
        # c. down next to the cup, d. let go
        p = m.plan_to(cup_fixed, offset)
        if not EXT_RANGE[0] <= p['ext_target'] <= EXT_RANGE[1]:
            raise RuntimeError(f"extension target {p['ext_target']:.3f} outside {EXT_RANGE}")
        log.info('Release: lowering the handle beside the cup')
        m.move_joints(['joint_lift', 'wrist_extension'], [p['lift_target'], p['ext_target']],
                      secs=secs)
        err = np.array(p['goal_base']) - m.grasp_in_base()
        log.info(f'Release: gripper-to-goal error (m) {np.round(err, 3)}; opening')
        m.move_joints([GRIPPER], [g('gripper_open')], secs=g('release_open_time'))
        time.sleep(g('release_settle'))
        # e. empty gripper straight up, clear of the handle
        m.move_joints(['joint_lift'],
                      [min(m.joints['joint_lift'] + g('retreat_up'), LIFT_RANGE[1])], secs=secs)

    def dry_run_text(self):
        rel = (f' then release the handle {np.round(self.release_offset(), 3)} m '
               'from the rim centre' if self.release else '')
        return (f'would hover {self.hover:.3f} m over the rim and dip '
                f'{self.dips}x by {self.dip_depth} m{rel}.')

    def at_cup(self, cup_fixed):
        self.steep()
        self.get_logger().info('DONE steeping.')
        if self.release:
            self.release_bag(cup_fixed)
            self.get_logger().info('DONE: bag released in the cup, handle outside.')
        if self.g('end_retract'):
            self.retract_end()

    def retract_end(self):
        """Arm in and lift down, out of the head camera's view for the next scan."""
        g, m = self.g, self.motion
        lift = max(m.joints['joint_lift'] - g('end_down'), LIFT_RANGE[0])
        self.get_logger().info(f'Retracting the arm to {g("end_retract_to"):.2f} m, '
                               f'lift down to {lift:.3f} m')
        m.move_joints(['wrist_extension', 'joint_lift'], [g('end_retract_to'), lift],
                      secs=g('release_time'), settle=True)


def main(args=None):
    run_node(SteepTea, args)


if __name__ == '__main__':
    main()
