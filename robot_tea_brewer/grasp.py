"""ROS 2 node: pick up the object once the gripper is at the pregrasp pose.

`-p object:=tea_bag` (default) or `-p object:=pitcher` sets the defaults below
(approach, sizes, carry wrist; see objects.py) - use the same as for pregrasp.

tea_bag: the orange tea-bag handle lying flat on the table, long axis
along base x. It is gripped at its neck: 14 mm wide (y) x 14 mm thick (z)
(`obj_width` / `obj_height`), centre `grasp_depth` below its top face.
pitcher: gripped from the side around the body at mid-height (`grasp_depth`), kept
upright (no carry roll).

When done (lifted, wrist in carry pose) it publishes where the grasp centre was
when the gripper closed (fixed frame, latched) on `grasp/grasped`: pour_milk puts
the object back there.

Waits for `pregrasp/target` (latched PointStamped in the fixed frame, published
by the `pregrasp` node when it is done). Use the same `approach` as pregrasp.

approach:=top (default) - gripper pointing down, rolled 90 deg (`wrist_roll`)
so the fingers close along base y, ACROSS the handle:
  1. opens the gripper, wrist down + rolled,
  2. aligns the extension over the handle at hover height,
  3. lowers the lift until the grasp centre is at the handle's mid-height
     (if the fingertips touch the table first, closes from there),
  4. closes the gripper (it stalls on the handle), 5. lifts by `lift_height`,
  6. (carry_wrist, default on) straightens the wrist (`carry_pitch`, 0 = level) and
     rolls it `carry_roll_delta` (-90 deg) from the pregrasp roll, ready for `steep_tea`, which keeps the wrist
     as it finds it,
  7. (retract_after, default on for both objects) retracts the arm to `retract_to`
     and lowers the lift `retract_down` at the same time, so the arm doesn't
     block the head camera during the cup scan that follows.

approach:=side - gripper level, for an upright object: sets the lift to grasp
height while `standoff` short, extends straight in (`insert_depth` past the
centre), closes and lifts.

DRY RUN with `-p execute:=false`: prints the plan and does not move.
Run it alongside / after `pregrasp`; it starts as soon as the target arrives.
"""
import threading
import time

import numpy as np
from geometry_msgs.msg import PointStamped
from rclpy.node import Node

from robot_tea_brewer.objects import object_preset
from robot_tea_brewer.stretch_motion import (
    EXT_RANGE, LATCHED, LIFT_RANGE, StretchMotion, declare_motion_parameters, run_node,
    sim_time_overrides)

GRIPPER = 'joint_gripper_finger_left'   # works in sim and on the real robot


class Grasp(Node):
    def __init__(self):
        super().__init__('grasp', parameter_overrides=sim_time_overrides())
        declare_motion_parameters(self)   # fixed_frame is taken from the target message
        d = self.declare_parameter
        obj = object_preset(self)
        d('target_topic', 'pregrasp/target')
        d('grasped_topic', 'grasp/grasped')
        d('execute', True)
        # gripped part, metres: width across the fingers, height (vertical extent)
        d('obj_width', obj['obj_width'])
        d('obj_height', obj['obj_height'])
        d('grasp_depth', obj['grasp_depth'])   # m, grasp centre below the top
        d('max_xy_err', 0.015)       # m, abort if the gripper is further off the block
        d('table_clearance', 0.004)  # m, keep grasp centre this far above the block bottom
        approach = d('approach', obj['approach']).value   # 'top' or 'side', as in pregrasp
        if approach not in ('side', 'top'):
            raise ValueError(f"approach must be 'side' or 'top', got {approach!r}")
        self.approach = approach
        d('wrist_pitch', 0.0 if approach == 'side' else -1.57)  # level / pointing down
        d('y_tol', 0.01)             # m, max extension error before closing
        # side: push the grasp centre this far PAST the block centre along the arm.
        # link_grasp_center sits near the fingertips, so without this only the tips
        # touch the block.
        d('insert_depth', obj['insert_depth'])
        d('wrist_yaw', 0.0)
        # top: roll 90 deg so the fingers close along base y, across a handle lying
        # along base x (use 0.0 if the object's narrow side is along x)
        d('wrist_roll', 1.57 if approach == 'top' else 0.0)
        # top: if the fingertips reach the table before the grasp centre reaches its
        # goal, close anyway when within this much (and stop pushing the lift down)
        d('contact_tol', 0.015)
        d('max_push', 0.02)          # m, max extra lift-down correction beyond the plan
        d('gripper_open', obj['gripper_open'])   # joint_gripper_finger_left (rad-ish units)
        d('gripper_close', -0.2)     # past contact -> squeezes the block
        d('close_wait', 2.0)         # s (wall) to let the fingers close before moving on
        d('miss_margin', 0.01)       # closed within this of gripper_close = missed the block
        d('lift_height', obj.get('lift_height', 0.10))   # m to raise the object after grasping
        d('retract_after', obj.get('retract_after', False))   # pull the arm in when done
        d('retract_to', 0.0)         # m wrist_extension for retract_after
        d('retract_down', obj.get('retract_down', 0.2))    # m to lower the lift while retracting
        d('carry_wrist', obj['carry_wrist'])   # after lifting, re-orient the wrist for steeping
        d('carry_pitch', 0.0)        # rad, level wrist
        d('carry_roll_delta', -1.57) # rad, roll relative to the roll after pregrasp (-90 deg)
        d('approach_secs', 4.0)
        d('z_tol', 0.01)             # m, max grasp-centre height error before closing

        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.arm_axis = np.asarray(g('arm_axis'), float)
        self.execute = g('execute')

        self.m = StretchMotion(self)
        self.started = False
        self.create_subscription(PointStamped, g('target_topic'), self.on_target, LATCHED)
        self.grasped_pub = self.create_publisher(PointStamped, g('grasped_topic'), LATCHED)
        self.get_logger().info(
            f'Waiting for {g("target_topic")} from pregrasp '
            f'({"EXECUTE" if self.execute else "DRY RUN"})...')

    def on_target(self, msg):
        if self.started:
            return
        self.started = True
        self.m.fixed = msg.header.frame_id
        target = np.array([msg.point.x, msg.point.y, msg.point.z])
        threading.Thread(target=self.run, args=(target,), daemon=True).start()

    def plan(self, target_fixed):
        """Lift / extension targets that put the grasp centre inside the block."""
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        obj = self.m.in_base(target_fixed)          # approx. block centre
        grip = self.m.grasp_in_base()
        half_h = g('obj_height') / 2
        top = obj[2] + half_h
        # grasp centre: grasp_depth below the top, but not into the table
        z_goal = max(top - g('grasp_depth'), obj[2] - half_h + g('table_clearance'))
        goal = np.array([obj[0], obj[1], z_goal])
        if self.approach == 'side':
            goal = goal + g('insert_depth') * self.arm_axis
        err = goal - grip
        lift_t = self.m.joints['joint_lift'] + float(err[2])
        ext_t = self.m.joints['wrist_extension'] + float(self.arm_axis @ err)
        warnings = []
        if abs(err[0]) > g('max_xy_err'):
            warnings.append(f'gripper {err[0]:+.3f} m off the block in base x '
                            '(re-run pregrasp)')
        if not LIFT_RANGE[0] <= lift_t <= LIFT_RANGE[1]:
            warnings.append(f'lift target {lift_t:.3f} outside {LIFT_RANGE}')
        if not EXT_RANGE[0] <= ext_t <= EXT_RANGE[1]:
            warnings.append(f'extension target {ext_t:.3f} outside {EXT_RANGE}')
        return {'obj_base': np.round(obj, 3).tolist(), 'goal_base': goal.tolist(),
                'x_err': float(err[0]), 'lift_target': lift_t, 'ext_target': ext_t,
                'warnings': warnings}

    def set_height(self, target_fixed, lift_cmd):
        """Closed-loop lift: returns the final lift command.

        move_joints can return while the joint is still short, and the lift
        settles ~1 cm below its command, so the measured error is ADDED to the
        command (re-sending the same target would not help).
        """
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        floor = max(lift_cmd - g('max_push'), LIFT_RANGE[0])   # don't ram the table
        self.m.move_joints(['joint_lift'], [lift_cmd], secs=g('approach_secs'))
        for attempt in range(3):
            time.sleep(0.5)
            err = np.array(self.plan(target_fixed)['goal_base']) - self.m.grasp_in_base()
            self.get_logger().info(f'Grasp-centre height error (m): {err[2]:+.3f}')
            if abs(err[2]) <= g('z_tol'):
                return lift_cmd
            new_cmd = min(max(lift_cmd + float(err[2]), floor), LIFT_RANGE[1])
            # still above the goal but the lift can't go lower (fingertips on the table)
            blocked = err[2] < 0 and (attempt == 2 or new_cmd == lift_cmd)
            if blocked and self.approach == 'top' and -err[2] <= g('contact_tol'):
                self.get_logger().warn(
                    f'grasp centre {-err[2]:.3f} m above the goal - fingertips probably on '
                    'the table; closing from here')
                return lift_cmd
            if attempt == 2:
                raise RuntimeError(f'grasp centre still {err[2]:+.3f} m off in z - '
                                   'lift blocked? (not closing the gripper)')
            lift_cmd = new_cmd
            self.m.move_joints(['joint_lift'], [lift_cmd])

    def extend_to(self, target_fixed):
        """Extend until the grasp centre is at the block along the arm axis."""
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        for attempt in range(2):
            p = self.plan(target_fixed)
            err = float(self.arm_axis @ (np.array(p['goal_base']) - self.m.grasp_in_base()))
            if abs(err) <= g('y_tol'):
                return
            if attempt == 1:
                self.get_logger().warn(f'extension still {err:+.3f} m off - closing anyway')
                return
            self.m.move_joints(['wrist_extension'], [p['ext_target']],
                             secs=g('approach_secs'))

    def publish_grasped(self, p_fixed):
        out = PointStamped()
        out.header.frame_id = self.m.fixed
        out.header.stamp = self.get_clock().now().to_msg()
        out.point.x, out.point.y, out.point.z = (float(c) for c in p_fixed)
        self.grasped_pub.publish(out)

    def run(self, target_fixed):
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        try:
            self.m.wait_for_joints()
            # pregrasp just finished: don't plan from TF older than its final pose
            self.m.mark_settled()
            self.get_logger().info(f'Target in {self.m.fixed}: {np.round(target_fixed, 3)}')
            p = self.plan(target_fixed)
            self.get_logger().info(f'Grasp plan: {p}')
            if not self.execute:
                self.get_logger().info('DRY RUN - rerun with -p execute:=true to move.')
                return
            if p['warnings']:
                raise RuntimeError('; '.join(p['warnings']))
            self.m.wait_for_server()
            roll0 = self.m.joints['joint_wrist_roll']   # roll left by pregrasp

            # 1. open + orient (wrist changes move the grasp centre -> replan after)
            self.m.move_joints([GRIPPER], [g('gripper_open')])
            self.m.move_joints(['joint_wrist_pitch', 'joint_wrist_yaw', 'joint_wrist_roll'],
                             [g('wrist_pitch'), g('wrist_yaw'), g('wrist_roll')])
            time.sleep(0.5)
            p = self.plan(target_fixed)
            if self.approach == 'side':
                # 2. grasp height while still short of the block, 3. straight in
                lift_cmd = self.set_height(target_fixed, p['lift_target'])
                self.extend_to(target_fixed)
            else:
                # 2. over the block at hover height, 3. straight down
                self.extend_to(target_fixed)
                lift_cmd = self.set_height(target_fixed, p['lift_target'])
            err = np.array(self.plan(target_fixed)['goal_base']) - self.m.grasp_in_base()
            self.get_logger().info(f'Grasp-centre error before closing (m): {np.round(err, 3)}')
            # 4. close
            # the fingers stall on the object short of gripper_close, so neither the
            # driver's goal (it waits for its ~10 s timeout) nor the settle check ever
            # sees it arrive: stop waiting after close_wait, the grip stays commanded
            self.m.move_joints([GRIPPER], [g('gripper_close')], settle=False,
                               result_timeout=g('close_wait'))
            time.sleep(1.0)
            closed = self.m.joints.get(GRIPPER)
            grasped_at = self.m.to_fixed(self.m.grasp_in_base())   # where the object stands
            # 5. lift
            self.m.move_joints(['joint_lift'],
                             [min(lift_cmd + g('lift_height'), LIFT_RANGE[1])])
            if closed is not None and closed <= g('gripper_close') + g('miss_margin'):
                self.get_logger().warn(
                    f'Gripper closed fully ({closed:.3f}) - it probably missed the block.')
                return
            # 6. carry pose for steeping (wrist straight, rolled from the pregrasp roll)
            if g('carry_wrist'):
                roll = roll0 + g('carry_roll_delta')
                self.get_logger().info(
                    f'Carry wrist: pitch {g("carry_pitch"):.2f}, roll {roll:.2f} '
                    f'({g("carry_roll_delta"):+.2f} from {roll0:.2f})')
                # separate moves: a rejected/clipped roll must not block the pitch
                self.m.set_wrist(g('carry_pitch'), g('wrist_yaw'))    # rotate up
                self.m.move_joints(['joint_wrist_roll'], [roll])      # rotate horizontal
                self.get_logger().info(
                    'Carry wrist reached: pitch '
                    f'{self.m.joints["joint_wrist_pitch"]:.2f}, '
                    f'roll {self.m.joints["joint_wrist_roll"]:.2f}')
            # 7. arm in, out of the head camera's view for the cup scan (before DONE:
            # run_pipeline.sh starts the scan on that line)
            if g('retract_after'):
                lift_down = max(self.m.joints['joint_lift'] - g('retract_down'),
                                LIFT_RANGE[0])
                self.get_logger().info(f'Retracting the arm to {g("retract_to"):.2f} m, '
                                       f'lift down to {lift_down:.3f} m')
                self.m.move_joints(['wrist_extension', 'joint_lift'],
                                   [g('retract_to'), lift_down], settle=True)
            self.get_logger().info(f'DONE. Block grasped and lifted (gripper {closed}).')
            # last: the next node (steep_tea / pour_milk) may start moving on this
            self.publish_grasped(grasped_at)
        except Exception as e:
            self.get_logger().error(f'Grasp aborted: {e}')


def main(args=None):
    run_node(Grasp, args)


if __name__ == '__main__':
    main()
