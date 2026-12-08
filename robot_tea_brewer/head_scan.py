"""ROS 2 node: sweep the Stretch head pan/tilt and point it at the target.

Default target: the orange block published by yolo_world_localizer on
`orange_block/position`. Override with `-p target_topic:=<topic>`.

By default (`full_sweep:=false`) it stops at the first detection made from an
image taken while the head was standing still at a waypoint, and leaves the head
pointed there (pointing it back if the detection arrives after the head moved on).
Detections from images taken while the head was moving are ignored.

That is fast but trusts a single detection, and YOLO-World sometimes gives the
wrong label (e.g. the paper cup reported as the milk pitcher when the pitcher
itself is not in view); `exclude_topics` and `min_hits` are not used in this
mode. With `-p full_sweep:=true` it is more robust; it
  1. visits the waypoints row by row (one row per tilt) and waits at each until
     the localizer has finished `looks` detection cycles on images taken after the
     head stopped (counted on its annotated image, published once per cycle with the
     camera image's stamp;
     at most `max_dwell` s). This adapts to the localizer's speed - in the sim with
     both localizers on the CPU a cycle can take ~9 s instead of `period` 0.5 s.
     Detections whose image stamp lies in that window count for the waypoint,
  2. groups the detections by position (`cluster_radius`; base_link, the base
     does not move during a scan),
  3. drops groups at a spot where an `exclude_topics` target (e.g. cup/position
     when looking for the pitcher) was seen MORE often - that spot is probably
     the other object,
  4. picks the group with the most detections (at least `min_hits`) and points
     the head back at the waypoint that saw it most often.
  Steps 2-4 also run after each tilt row: if a row already found the target, the
  remaining rows are skipped.
  With `confirm_topics` (e.g. gripper/milk_pitcher/position: the gripper camera
  labels the pitcher reliably, the head camera often calls it a paper cup), the
  gripper camera's detection decides between candidates (see `pick`). The base and
  arm do not move during the scan, so all its detections count; it only helps if
  the gripper camera can see the table from the arm's current pose.
In both modes the next tilt row is only scanned if the target was not found in the
rows before it.
Then it logs 'Target localized ...' (tools/run_pipeline.sh waits for that), or
'Scan finished, target not found.' Both modes end with these messages.
"""
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import PointStamped
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import Image
from trajectory_msgs.msg import JointTrajectoryPoint


def cluster(points, radius):
    """Greedy clustering: list of index lists, each within `radius` of its running mean."""
    groups, means = [], []
    for i, p in enumerate(points):
        for g, m in zip(groups, means):
            if np.linalg.norm(p - m) <= radius:
                g.append(i)
                m[:] = np.mean([points[j] for j in g], axis=0)
                break
        else:
            groups.append([i])
            means.append(np.array(p, float))
    return groups, means


class HeadScan(Node):
    def __init__(self):
        super().__init__('head_scan')
        d = self.declare_parameter
        d('target_topic', 'orange_block/position')
        d('action_name', '/stretch_controller/follow_joint_trajectory')
        d('pan_center', -1.57)       # rad; 0 = straight ahead, negative = right (table side)
        d('pan_range', 0.7)         # sweep +/- this much
        d('pan_steps', 4)
        # rad, one pan row each, in order; more negative = looks further down. A row is
        # only scanned if the rows before it did not find the target.
        d('tilts', [-0.8, -0.4])
        d('move_time', 2.0)         # s per move
        d('dwell', 3.0)             # s per waypoint when no annotated images arrive
        d('annotated_topic', 'yolo_world/annotated_image')   # one per localizer cycle
        d('looks', 2)               # localizer cycles per waypoint
        d('max_dwell', 30.0)        # s, give up waiting for `looks` cycles
        d('full_sweep', False)      # True: visit every waypoint, then pick the best group
        d('cluster_radius', 0.05)   # m, detections closer than this are the same object
        d('min_hits', 2)            # detections a group needs to count as the target
        # other localizer topics whose objects can be mistaken for the target
        d('exclude_topics', [''])
        # full_sweep only: topics of another camera that reliably sees the target (same
        # base_link frame), used to cross-check the head camera's candidates
        d('confirm_topics', [''])
        d('confirm_radius', 0.12)   # m, head vs gripper camera disagree by up to ~8 cm

        p = lambda n: self.get_parameter(n).value  # noqa: E731
        c, r, n = p('pan_center'), p('pan_range'), p('pan_steps')
        pans = [c - r + 2 * r * i / (n - 1) for i in range(n)]
        self.row_len = n            # waypoints per tilt row
        self.waypoints = []
        for k, tilt in enumerate(p('tilts')):
            row = pans if k % 2 == 0 else pans[::-1]  # zig-zag
            self.waypoints += [(pan, tilt) for pan in row]

        self.full_sweep = p('full_sweep')
        self.radius, self.min_hits = p('cluster_radius'), p('min_hits')
        self.target = p('target_topic')
        self.hits = []          # (xyz, waypoint index) for the target
        self.excluded = []      # (xyz, waypoint index) of other targets
        self.confirms = []      # xyz from confirm_topics
        self.confirm_radius = p('confirm_radius')
        self.windows = []       # (t_start, t_end or None, waypoint index), wall time
        self.done = False
        self.i = 0
        self.client = ActionClient(self, FollowJointTrajectory, p('action_name'))
        self.create_subscription(PointStamped, self.target, self.on_target, 10)
        for t in p('exclude_topics'):
            if t:
                self.create_subscription(PointStamped, t, self.on_excluded, 10)
        for t in p('confirm_topics'):
            if t:
                self.create_subscription(PointStamped, t, self.on_confirm, 10)
        self.looks, self.seen = p('looks'), 0
        self.got_images = False     # localizer annotated images seen at all
        self.create_subscription(Image, p('annotated_topic'), self.on_image, 1)
        self.timer = None
        self.get_logger().info('Waiting for trajectory action server...')
        self.client.wait_for_server()
        self.next_waypoint()

    # ---------- detections ----------
    @staticmethod
    def stamp_s(msg):
        """Image time of a detection; arrival time if the stamp is on another clock."""
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        return t if abs(time.time() - t) < 60.0 else time.time()

    def window_of(self, t):
        for start, end, idx in self.windows:
            if start <= t and (end is None or t <= end):
                return idx
        return None

    def on_target(self, msg):
        if self.done:
            return
        idx = self.window_of(self.stamp_s(msg))
        if idx is None:
            return              # image taken while the head was moving
        xyz = np.array([msg.point.x, msg.point.y, msg.point.z])
        if self.full_sweep:
            self.hits.append((xyz, idx))
        else:
            self.stop_at_first(xyz, idx)

    def stop_at_first(self, xyz, idx):
        self.done = True        # no further waypoints / detections
        self.cancel_dwell_timer()
        text = (f'Target localized at {np.round(xyz, 3)} (base_link, first detection) '
                f'({self.target}).')
        start, end, current = self.windows[-1]
        if end is None and current == idx:
            self.finish(text)   # still standing at the waypoint that saw it
            return
        # the detection arrived after the head left that waypoint: go back
        pan, tilt = self.waypoints[idx]
        self.get_logger().info(f'Detection came from pan {pan:.2f}, tilt {tilt:.2f} - '
                               'pointing the head back')
        self.send_head(pan, tilt, lambda _fut: self.finish(text))

    def on_excluded(self, msg):
        idx = None if self.done else self.window_of(self.stamp_s(msg))
        if idx is not None:
            self.excluded.append((np.array([msg.point.x, msg.point.y, msg.point.z]), idx))

    def on_confirm(self, msg):
        if not self.done:
            self.confirms.append(np.array([msg.point.x, msg.point.y, msg.point.z]))

    # ---------- result ----------
    def finish(self, text, warn=False):
        self.done = True
        (self.get_logger().warn if warn else self.get_logger().info)(text)

    def confirmed_position(self):
        """(mean, count) of the largest group of confirm_topics detections, or (None, 0)."""
        if not self.confirms:
            return None, 0
        groups, means = cluster(self.confirms, self.radius)
        k = max(range(len(groups)), key=lambda i: len(groups[i]))
        return means[k], len(groups[k])

    def waypoint_facing(self, xyz):
        """First-row waypoint whose pan points closest to xyz (base_link, head ~ above
        the base origin)."""
        bearing = np.arctan2(xyz[1], xyz[0])
        return min(range(self.row_len), key=lambda i: abs(self.waypoints[i][0] - bearing))

    def pick(self):
        """Best (mean xyz, waypoint index, hits) or None.

        With a confirm_topics detection (the gripper camera) at `conf`:
          1. a head candidate within `confirm_radius` of it wins, even if the excluded
             target was seen there more often or it has fewer than `min_hits`,
          2. else, if the head camera saw only the excluded target (e.g. 'cup') near
             it, that spot is taken: the head camera mislabeled the target,
          3. else, if the confirm camera saw it at least `min_hits` times, its own
             position is used and the head points the nearest waypoint at it (the head
             camera may see it but fail to localize it, e.g. no table depth below it),
          4. else the head camera's own best is used.
        """
        log = self.get_logger()
        conf, n_conf = self.confirmed_position()
        if conf is not None:
            log.info(f'  confirm camera: target at {np.round(conf, 3)} '
                     f'({n_conf} of {len(self.confirms)} detections)')
        near_conf = (lambda x: conf is not None
                     and np.linalg.norm(x - conf) <= self.confirm_radius)
        confirmed, best = self.pick_from_head(near_conf)
        if confirmed is not None:
            return confirmed            # 1.
        if conf is None:
            return best
        # 2. head camera never called it the target there; did it see the excluded one?
        near = [(x, i) for x, i in self.excluded if near_conf(x)]
        if not near:
            if n_conf >= self.min_hits:     # 3.
                idx = self.waypoint_facing(conf)
                other = '' if best is None else f' (ignoring its {np.round(best[0], 3)})'
                log.warn('  the head camera did not localize anything near the confirm '
                         f'camera\'s position{other} - using the confirm camera\'s position')
                return conf, idx, n_conf
            if best is not None:            # 4.
                log.warn(f'  the head camera saw nothing near the confirm camera\'s '
                         f'position; using its own best {np.round(best[0], 3)}')
            return best
        views = [i for _x, i in near]
        m = np.mean([x for x, _i in near], axis=0)
        log.info(f'  head camera saw the excluded target {len(near)} times at '
                 f'{np.round(m, 3)} (waypoints {sorted(set(views))}), where the confirm '
                 'camera sees the target - taking it as the target (mislabeled)')
        return m, max(set(views), key=views.count), len(near)

    def pick_from_head(self, near_conf):
        """(best group with near_conf(mean) True, best other group); each may be None."""
        log = self.get_logger()
        if not self.hits:
            return None, None
        pts = [h[0] for h in self.hits]
        groups, means = cluster(pts, self.radius)
        best, best_confirmed = None, None
        for g, m in zip(groups, means):
            views = [self.hits[j][1] for j in g]
            cand = (m, max(set(views), key=views.count), len(g))
            if near_conf(m):
                log.info(f'  candidate {np.round(m, 3)}: {len(g)} hits from waypoints '
                         f'{sorted(set(views))} - confirmed by the confirm camera')
                if best_confirmed is None or len(g) > best_confirmed[2]:
                    best_confirmed = cand
                continue
            n_other = sum(np.linalg.norm(e - m) <= self.radius for e, _i in self.excluded)
            log.info(f'  candidate {np.round(m, 3)}: {len(g)} hits from waypoints '
                     f'{sorted(set(views))}, {n_other} hits of excluded targets there')
            if n_other > len(g):
                log.info('    -> dropped: probably another object')
                continue
            if len(g) < self.min_hits:
                continue
            if best is None or len(g) > best[2]:
                best = cand
        return best_confirmed, best

    def conclude(self):
        best = self.pick()
        if best is None:
            self.finish('Scan finished, target not found.', warn=True)
            return
        m, idx, n = best
        pan, tilt = self.waypoints[idx]
        self.get_logger().info(
            f'Best: {np.round(m, 3)} ({n} hits) - pointing the head back to pan {pan:.2f}, '
            f'tilt {tilt:.2f}')
        self.send_head(pan, tilt, lambda _fut: self.finish(
            f'Target localized at {np.round(m, 3)} (base_link, {n} hits) ({self.target}).'))

    # ---------- motion ----------
    def send_head(self, pan, tilt, on_done):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = ['joint_head_pan', 'joint_head_tilt']
        pt = JointTrajectoryPoint(positions=[pan, tilt])
        t = self.get_parameter('move_time').value
        pt.time_from_start = Duration(sec=int(t), nanosec=int((t % 1) * 1e9))
        goal.trajectory.points = [pt]
        self.get_logger().info(f'Head -> pan {pan:.2f}, tilt {tilt:.2f}')

        def accepted(fut):
            handle = fut.result()
            if not handle.accepted:
                self.finish('Goal rejected', warn=True)
                return
            handle.get_result_async().add_done_callback(on_done)
        self.client.send_goal_async(goal).add_done_callback(accepted)

    def next_waypoint(self):
        if self.done:
            return
        if self.i >= len(self.waypoints):
            self.conclude()
            return
        if self.full_sweep and self.i % self.row_len == 0 and self.i > 0:
            # a tilt row is finished: skip the remaining rows if it found the target
            self.get_logger().info(f'Tilt row {self.i // self.row_len} done, checking hits:')
            if self.pick() is not None:
                self.conclude()
                return
            self.get_logger().info('  not found yet - trying the next tilt')
        pan, tilt = self.waypoints[self.i]
        self.i += 1
        self.send_head(pan, tilt, self.on_arrived)

    def on_arrived(self, _fut):
        if self.done:
            return              # stopped while moving here (goal was preempted)
        # look from here until `looks` localizer cycles ran on images taken from here
        # (or `max_dwell` s; `dwell` s if the localizer's images never arrive)
        self.windows.append((time.time(), None, self.i - 1))
        self.seen = 0
        wait = self.get_parameter('max_dwell' if self.got_images else 'dwell').value
        self.timer = self.create_timer(wait, self.on_dwell)

    def on_image(self, msg):
        self.got_images = True
        if self.done or not self.windows or self.windows[-1][1] is not None:
            return              # not dwelling
        t = self.stamp_s(msg)
        if t < self.windows[-1][0]:
            return              # image taken before the head stopped here
        self.seen += 1
        if self.seen >= self.looks:
            # the cycle's detections were published just before its annotated image
            self.on_dwell(end=t + 1e-3)

    def on_dwell(self, end=None):
        if self.timer is None:
            return
        self.cancel_dwell_timer()
        start, _, idx = self.windows[-1]
        self.windows[-1] = (start, end if end is not None else time.time(), idx)
        self.next_waypoint()

    def cancel_dwell_timer(self):
        if self.timer is not None:
            self.timer.cancel()
            self.destroy_timer(self.timer)
            self.timer = None


def main(args=None):
    rclpy.init(args=args)
    node = HeadScan()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()   # Ctrl-C may already have shut the context down


if __name__ == '__main__':
    main()
