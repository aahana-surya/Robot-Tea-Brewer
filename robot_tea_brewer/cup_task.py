"""Shared base for nodes that carry the gripped object to the cup and act there.

Used by steep_tea (tea bag: dip, release) and pour_milk (pitcher: tilt, put back).
The flow is the same for both:
  1. collect `samples` cup positions from `cup_topic` (yolo_world_localizer, centre
     of the cup axis at the rim) and add `cup_correction` (base_link, the real head
     camera's error; default per subclass, [0, 0, 0] turns it off), then
  2. prepare(cup)            - subclass hook (e.g. pick the pour side), then on a
     DRY RUN (-p execute:=false) log dry_run_text() and stop, otherwise
  3. go_over_cup(cup)        - grasp centre to cup + cup_offset() (base_link), with
     the lift raised before the base moves so the load clears the table; the wrist
     is kept as `grasp` left it,
  4. (refine, default per subclass) re-measure the cup with the GRIPPER camera and
     move again (needs `yolo_world_localizer -r __ns:=/gripper -p camera:=gripper`).
     If nothing arrives within `refine_timeout`, or the new position is more than
     `max_correction` from the head estimate, the head-camera position is kept,
  5. at_cup(cup)             - subclass: the actual task.
The last log line is `<node name> FINISHED.` on success or `<node name> aborted: ...`
on failure (tools/run_pipeline.sh waits for these).
"""
import numpy as np
from rclpy.node import Node

from robot_tea_brewer.stretch_motion import (
    StretchMotion, TargetSampler, declare_motion_parameters, refine_target, sim_time_overrides)


class CupTask(Node):
    def __init__(self, name, refine=True, cup_correction=(0.0, 0.0, 0.0)):
        super().__init__(name, parameter_overrides=sim_time_overrides())
        declare_motion_parameters(self)
        d = self.declare_parameter
        d('cup_topic', 'cup/position')
        # m, base_link axes, added to the head-camera cup estimate (its real-robot error)
        d('cup_correction', list(cup_correction))
        d('samples', 10)
        # m: use only the largest group of cup samples this close together (drops
        # occasional detections of the pitcher as the cup); 0 = plain median
        d('cluster_radius', 0.05)
        d('execute', True)
        d('refine', refine)                     # re-measure with the gripper camera
        d('refine_topic', 'gripper/cup/position')
        d('refine_samples', 5)
        d('refine_timeout', 30.0)               # s (wall) to wait for the gripper samples
        d('max_correction', 0.08)               # m, larger -> distrust the gripper camera
        self.motion = StretchMotion(self)

    def g(self, name):
        return self.get_parameter(name).value

    def start(self):
        """Call at the end of the subclass __init__: starts collecting cup samples."""
        g = self.g
        self.execute, self.refine = g('execute'), g('refine')
        self.refiner = (TargetSampler(self, self.motion, g('refine_topic'), g('refine_samples'),
                                      cluster_radius=g('cluster_radius'))
                        if self.refine else None)
        self.sampler = TargetSampler(self, self.motion, g('cup_topic'), g('samples'), self._run,
                                     cluster_radius=g('cluster_radius'))
        self.get_logger().info(
            f'Collecting {g("samples")} cup samples '
            f'({"EXECUTE" if self.execute else "DRY RUN"})...')

    # ---- subclass hooks ----
    def cup_offset(self):
        """Grasp-centre goal relative to the rim centre: base_link 3-vector or a height."""
        raise NotImplementedError

    def prepare(self, cup_fixed):
        """Called (joints known, nothing moved yet) before the dry-run check."""

    def dry_run_text(self):
        return ''

    def at_cup(self, cup_fixed):
        raise NotImplementedError

    # ---- shared ----
    def go_over_cup(self, cup_fixed):
        # keep the wrist as `grasp` left it
        return self.motion.go_to(cup_fixed, self.cup_offset(), wrist=self.motion.wrist(),
                                 raise_before_drive=True)

    def refine_cup(self, head_fixed):
        """Re-measure with the gripper camera and move again; returns the cup position used."""
        new = refine_target(self, self.refiner, head_fixed, self.g('refine_timeout'),
                            self.g('max_correction'), 'cup')
        if new is None:
            return head_fixed
        self.go_over_cup(new)
        return new

    def _run(self, cup_fixed):
        m, log = self.motion, self.get_logger()
        try:
            m.wait_for_joints()
            corr = np.asarray(self.g('cup_correction'), float)
            if np.any(corr):
                _, R = m.pose_in_fixed(fresh=True)
                fixed = R @ corr
                log.info(f'Cup correction {corr.round(3)} (base_link) = {fixed.round(3)} in '
                         f'{m.fixed}: {np.round(cup_fixed, 3)} -> {np.round(cup_fixed + fixed, 3)}')
                cup_fixed = cup_fixed + fixed
            log.info(f'Cup rim in {m.fixed}: {cup_fixed.round(3)}')
            m.wait_for_joints()
            self.prepare(cup_fixed)
            if not self.execute:
                log.info(f'DRY RUN - {self.dry_run_text()} Use -p execute:=true to move.')
                return
            self.go_over_cup(cup_fixed)
            if self.refine:
                cup_fixed = self.refine_cup(cup_fixed)
            self.at_cup(cup_fixed)
            log.info(f'{self.get_name()} FINISHED.')
        except Exception as e:
            log.error(f'{self.get_name()} aborted: {e}')
        finally:
            m.stop()
