"""ROS 2 node: move Stretch's gripper to a pregrasp pose next to the target object.

`-p object:=tea_bag` (default) or `-p object:=pitcher` selects the target and
the defaults for it (topic, approach, standoff, ... see objects.py).

Reads the target position from the object's topic (`orange_block/position` /
`milk_pitcher/position`, published by yolo_world_localizer, base_link frame;
override with `-p tag_topic:=...`), shifted by `target_dz` to the object's centre
(the pitcher is published at its rim), then (see StretchMotion.go_to):
  1. sets the wrist: pointing down and rolled 90 deg (pitch -1.57, roll 1.57,
     `approach:=top`, default - for the flat orange handle) or level
     (pitch 0, `approach:=side` - for an upright block),
  2. drives the base forward/back so the gripper is level with the target in x,
  3. moves the lift to the pregrasp height (arm still retracted),
  4. extends the arm until the gripper is `standoff` short of the object (side)
     or `hover` above it (top),
  5. (refine, default on) re-measures the object with the GRIPPER camera, which is
     now close to it and sees it much larger than the head camera did, then
     repeats 2-4 with that position. Needs a second localizer instance:
       ros2 run robot_tea_brewer yolo_world_localizer --ros-args \
           -r __ns:=/gripper -p camera:=gripper
     If the gripper camera reports nothing within `refine_timeout`, or a position
     more than `max_correction` from the head estimate (probably a wrong
     detection), the head-camera position is kept - or, with `refine_required`
     (default on for the pitcher), pregrasp aborts. With `refine_trust_max` (pitcher:
     0.35 m) corrections up to that far are accepted: the gripper camera is then
     trusted over the head camera, and the arm is pulled in before moving there.

`cross_check` (default on for the pitcher): before moving, the gripper camera (from
wherever the arm is) is also asked where the object is. If it sees it more than
`max_correction` from the head camera's position, or the head camera reports nothing
within `head_timeout` (e.g. it calls the pitcher a paper cup), the gripper camera's
position is used. If the gripper camera sees nothing, the head position is used.

When done it publishes the target (fixed frame, latched) on `pregrasp/target`;
the `grasp` node waits for that message before picking the object up.

DRY RUN with `-p execute:=false`: prints the plan and does not move.
Needs the base in navigation mode (the node calls /switch_to_navigation_mode).
"""
import threading

import numpy as np
from geometry_msgs.msg import PointStamped
from rclpy.node import Node

from robot_tea_brewer.objects import object_preset
from robot_tea_brewer.stretch_motion import (
    LATCHED, WRIST_DOWN, StretchMotion, TargetSampler, declare_motion_parameters,
    refine_target, run_node, sim_time_overrides)


class Pregrasp(Node):
    def __init__(self):
        super().__init__('pregrasp', parameter_overrides=sim_time_overrides())
        declare_motion_parameters(self)
        d = self.declare_parameter
        obj = object_preset(self)
        # YOLO-World detection (yolo_world_localizer), base_link frame
        d('tag_topic', obj['topic'])
        d('target_dz', obj['target_dz'])        # m added to the detected height
        # 'side': gripper level (pitch 0), stops `standoff` short of the object at
        #         about grasp height; `grasp` then extends straight in.
        # 'top' : gripper pointing down, `hover` above the object.
        d('approach', obj['approach'])
        d('hover', 0.10)         # m above the object (top)
        d('wrist_roll', 1.57)    # top: fingers close along base y
        d('standoff', obj['standoff'])   # m short of the object along the arm (side)
        # m above the object centre (side). Defaults to the height `grasp` will close at
        # (grasp_depth below the top), so grasp only has to extend, not move the lift.
        d('side_z', obj['obj_height'] / 2 - obj['grasp_depth'])
        d('samples', 5)
        d('execute', True)
        d('refine', obj['refine'])              # re-measure with the gripper camera
        d('refine_topic', 'gripper/' + obj['topic'])
        d('refine_samples', 5)
        d('refine_timeout', 30.0)               # s (wall) to wait for the gripper samples
        d('max_correction', obj.get('max_correction', 0.08))  # m, larger -> distrust the gripper camera
        d('refine_required', obj.get('refine_required', False))  # abort if the refine fails
        # m, accept gripper-camera corrections up to this far (> max_correction); 0 = off
        d('refine_trust_max', obj.get('refine_trust_max', 0.0))
        # check the head position against the gripper camera before moving
        d('cross_check', obj.get('cross_check', False))
        d('cross_check_samples', 3)
        d('cross_check_timeout', 15.0)          # s (wall) for the gripper samples
        d('head_timeout', 30.0)                 # s without head samples -> gripper camera
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.execute, self.approach = g('execute'), g('approach')
        arm_axis = np.asarray(g('arm_axis'), float)
        if self.approach == 'side':
            self.offset = -g('standoff') * arm_axis + [0.0, 0.0, g('side_z')]
            self.wrist = (0.0, 0.0, 0.0)
        elif self.approach == 'top':
            self.offset = np.array([0.0, 0.0, g('hover')])
            self.wrist = (WRIST_DOWN, 0.0, g('wrist_roll'))
        else:
            raise ValueError(f"approach must be 'side' or 'top', got {self.approach!r}")

        self.motion = StretchMotion(self)
        self.target_pub = self.create_publisher(PointStamped, 'pregrasp/target', LATCHED)
        self.refine = g('refine')
        self.refine_timeout, self.max_corr = g('refine_timeout'), g('max_correction')
        dz = g('target_dz')
        self.refiner = (TargetSampler(self, self.motion, g('refine_topic'), g('refine_samples'),
                                      dz=dz) if self.refine else None)
        self.cross_check = g('cross_check')
        self.get_logger().info(
            f'Collecting {g("samples")} target samples '
            f'({"EXECUTE" if self.execute else "DRY RUN"})...')
        if not self.cross_check:
            self.sampler = TargetSampler(self, self.motion, g('tag_topic'), g('samples'),
                                         self.run, dz=dz)
            return
        self.sampler = TargetSampler(self, self.motion, g('tag_topic'), g('samples'), dz=dz)
        self.checker = TargetSampler(self, self.motion, g('refine_topic'),
                                     g('cross_check_samples'), dz=dz)
        threading.Thread(target=self.start_cross_checked, daemon=True).start()

    def start_cross_checked(self):
        """Head-camera target, checked against the gripper camera; then run()."""
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        log = self.get_logger()
        head = self.sampler.collect(timeout=g('head_timeout'), skip=0)
        if head is None:
            log.warn(f'No head-camera target within {g("head_timeout")} s - asking the '
                     'gripper camera')
        else:
            log.info(f'Head camera: {np.round(head, 3)}; cross-checking with the gripper '
                     f'camera ({self.checker.topic})...')
        grip = self.checker.collect(timeout=g('cross_check_timeout'), skip=0)
        if grip is None:
            if head is None:
                log.error('Pregrasp aborted: neither camera reports the object.')
                return
            log.info('Gripper camera does not see it from here - using the head camera.')
            self.run(head)
            return
        if head is None:
            log.warn(f'Using the gripper camera\'s position {np.round(grip, 3)}.')
            self.run(grip)
            return
        diff = np.linalg.norm(grip - head)
        if diff > self.max_corr:
            log.warn(f'Gripper camera sees it at {np.round(grip, 3)}, {diff * 100:.1f} cm from '
                     'the head camera (probably another object there) - using the gripper '
                     'camera.')
            self.run(grip)
            return
        log.info(f'Gripper camera agrees ({diff * 100:.1f} cm) - using the head camera.')
        self.run(head)

    def refine_target(self, head_fixed, err):
        """Re-measure with the gripper camera and move again; returns (target, err)."""
        new = refine_target(self, self.refiner, head_fixed, self.refine_timeout,
                            self.max_corr, 'object',
                            max_trusted=self.get_parameter('refine_trust_max').value)
        if new is None:
            if self.get_parameter('refine_required').value:
                raise RuntimeError('gripper-camera refine failed and refine_required is set - '
                                   'not grasping at the head-camera estimate')
            return head_fixed, err
        if np.linalg.norm(new - head_fixed) <= self.max_corr:
            return new, self.motion.go_to(new, self.offset, wrist=self.wrist)
        # a trusted large correction: pull the arm in before moving (side approach lowers
        # the lift next to the table), then re-measure from the new pose
        err = self.motion.go_to(new, self.offset, wrist=self.wrist,
                                retract_first=(self.approach == 'side'))
        again = refine_target(self, self.refiner, new, self.refine_timeout,
                              self.max_corr, 'object')
        if again is None:
            return new, err
        return again, self.motion.go_to(again, self.offset, wrist=self.wrist)

    def publish_target(self, tag_fixed):
        out = PointStamped()
        out.header.frame_id = self.motion.fixed
        out.header.stamp = self.get_clock().now().to_msg()
        out.point.x, out.point.y, out.point.z = (float(c) for c in tag_fixed)
        self.target_pub.publish(out)
        self.get_logger().info('Published pregrasp/target - grasp node may proceed.')

    def run(self, tag_fixed):
        m = self.motion
        try:
            self.get_logger().info(f'Target in {m.fixed}: {np.round(tag_fixed, 3)}')
            m.wait_for_joints()
            if not self.execute:
                p = m.plan_to(tag_fixed, self.offset)
                self.get_logger().info(f'Plan (current wrist pose): {p}')
                self.get_logger().info('DRY RUN - rerun with -p execute:=true to move.')
                return
            # side approach lowers the lift, so pull the arm in first (a previous
            # run may have left it extended over the table)
            err = m.go_to(tag_fixed, self.offset, wrist=self.wrist,
                          retract_first=(self.approach == 'side'))
            if self.refine:
                tag_fixed, err = self.refine_target(tag_fixed, err)
            self.get_logger().info(
                f'DONE ({self.approach}). Gripper-to-pregrasp error in base_link (m): '
                f'{np.round(err, 3)}')
            self.publish_target(tag_fixed)
        except Exception as e:
            self.get_logger().error(f'Pregrasp aborted: {e}')
        finally:
            m.stop()


def main(args=None):
    run_node(Pregrasp, args)


if __name__ == '__main__':
    main()
