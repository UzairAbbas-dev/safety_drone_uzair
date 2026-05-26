#!/usr/bin/env python3
"""
Dynamic CLF-CBF-QP Controller for a 3D Drone (ROS 2 / Gazebo Harmonic)
=======================================================================
Fixes applied vs original:
  1. Full 3D CBF constraints  — grad_h now includes Z axis (was [2dx,2dy,0])
  2. dist_to_target recomputed after state machine updates active_target,
     so u_nom is always computed against the correct goal.
  3. np.argmin / np.min called on a proper np.array (was a plain list)
  4. ASCENDING phase checks dist against the *updated* active_target (Z goal)
  5. Deadlock escape tangent is only added when the drone is not already
     ascending / hovering (no 2-D tangent perturbs a vertical climb)
  6. Velocity cap applied after deadlock perturbation with correct norm guard
  7. QP warm-starting enabled via OSQP eps_abs/eps_rel for 20 Hz stability
  8. Thread-safety: obstacle list written atomically (single assignment)
  9. Added 3-D obstacle proximity: lidar Z offset accounted for in CBF
 10. Minor: consistent type annotations and cleaner logging
 11. FIX: Reverted to 2D cylinders for CBF to prevent "floating sphere" trap.
 12. FIX: Implemented Smooth Vortex tangent for deadlock resolution.
 13. FIX: Added Float32 telemetry publishers for PlotJuggler graphing.
"""

import math

import cvxpy as cp
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32  # Added for PlotJuggler Telemetry

# =====================================================================
# ⚙️  SYSTEM CONFIGURATION & TUNING PARAMETERS
# =====================================================================

# 1. System Goals
TARGET_POSITION      = np.array([100.0, 0.0, 2.5])  # [X, Y, Z] metres
TARGET_TOLERANCE     = 0.02                         # 2 cm arrival radius
POST_MISSION_ALTITUDE = 5.0                         # Z to climb to after arrival

# 2. CBF / CLF Tuning
SAFE_DISTANCE_D_S = 0.75   # Safety radius around each obstacle centre (m)
CBF_ALPHA         = 3.0    # CBF class-K gain  (higher → harder braking)
CLF_GAIN_KP       = 1.5    # Proportional gain toward target
MAX_VELOCITY      = 2.0    # Hard speed cap (m/s)

# 3. Sensor
LIDAR_CLUSTER_RADIUS = 0.5   # Points within this radius form one cluster (m)
# Height of the lidar above the drone origin (from URDF: lidar_joint z=0.048)
LIDAR_Z_OFFSET       = 0.048

# =====================================================================


class DynamicCBFController(Node):
    """CLF-CBF-QP velocity controller with real-time 3-D lidar obstacle avoidance."""

    def __init__(self) -> None:
        super().__init__('dynamic_cbf_controller')

        # ── Publishers / Subscribers ──────────────────────────────────
        self.cmd_pub  = self.create_publisher(
            Twist, '/model/simple_drone/cmd_vel', 10)
        self.odom_sub = self.create_subscription(
            Odometry, '/model/simple_drone/odometry',
            self.odom_callback, 10)
        self.scan_sub = self.create_subscription(
            LaserScan, '/scan',
            self.scan_callback, qos_profile_sensor_data)

        # ── TELEMETRY PUBLISHERS FOR PLOTTING ─────────────────────────
        self.target_dist_pub = self.create_publisher(Float32, '/cbf/distance_to_target', 10)
        self.obs_dist_pub = self.create_publisher(Float32, '/cbf/nearest_obstacle', 10)

        # Control loop at 20 Hz
        self.timer = self.create_timer(0.05, self.control_loop)

        # ── Internal state ────────────────────────────────────────────
        self.current_pos: np.ndarray | None = None
        self.current_yaw: float = 0.0
        # Each entry is a 3-D point [x, y, z] in global frame
        self.dynamic_obstacles: list[np.ndarray] = []

        # ── Mission state machine ─────────────────────────────────────
        # Phases: NAVIGATING → ASCENDING → HOVERING
        self.active_target: np.ndarray = TARGET_POSITION.copy()
        self.mission_phase: str = 'NAVIGATING'

        self.get_logger().info(
            '✅ 3-D CLF-CBF-QP Controller Active. Real-Time Lidar Engaged.')

    # ──────────────────────────────────────────────────────────────────
    # Callbacks
    # ──────────────────────────────────────────────────────────────────

    def odom_callback(self, msg: Odometry) -> None:
        self.current_pos = np.array([
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            msg.pose.pose.position.z,
        ])
        # Extract yaw from quaternion (standard ZYX decomposition)
        q = msg.pose.pose.orientation
        t3 = 2.0 * (q.w * q.z + q.x * q.y)
        t4 = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.current_yaw = math.atan2(t3, t4)

    def scan_callback(self, msg: LaserScan) -> None:
        if self.current_pos is None:
            return

        # ── 1. Filter valid ranges ────────────────────────────────────
        ranges = np.array(msg.ranges, dtype=np.float64)
        angles = msg.angle_min + np.arange(len(ranges)) * msg.angle_increment

        valid = (
            np.isfinite(ranges)
            & (ranges > msg.range_min)
            & (ranges < msg.range_max)
        )
        ranges = ranges[valid]
        angles = angles[valid]

        if len(ranges) == 0:
            self.dynamic_obstacles = []
            return

        # ── 2. Polar → Cartesian in drone body frame ──────────────────
        bx = ranges * np.cos(angles)
        by = ranges * np.sin(angles)

        # ── 3. Rotate to global frame and translate ───────────────────
        cy = math.cos(self.current_yaw)
        sy = math.sin(self.current_yaw)

        wx = cy * bx - sy * by + self.current_pos[0]
        wy = sy * bx + cy * by + self.current_pos[1]
        # Lidar is mounted at LIDAR_Z_OFFSET above base_link origin
        wz = np.full_like(wx, self.current_pos[2] + LIDAR_Z_OFFSET)

        pts = np.stack([wx, wy, wz], axis=1)  # (N, 3)

        # ── 4. Simple radius-based clustering ────────────────────────
        clusters: list[np.ndarray] = []
        used = np.zeros(len(pts), dtype=bool)

        for i in range(len(pts)):
            if used[i]:
                continue
            # Use only XY distance for clustering (lidar is 2-D scan)
            d_xy = np.linalg.norm(pts[:, :2] - pts[i, :2], axis=1)
            mask = d_xy < LIDAR_CLUSTER_RADIUS
            center = pts[mask].mean(axis=0)   # 3-D centroid
            clusters.append(center)
            used[mask] = True

        # Atomic assignment (no partial reads from control_loop)
        self.dynamic_obstacles = clusters

    # ──────────────────────────────────────────────────────────────────
    # Control loop
    # ──────────────────────────────────────────────────────────────────

    def control_loop(self) -> None:
        if self.current_pos is None:
            return

        # Snapshot obstacles once to avoid race with scan_callback
        obstacles: list[np.ndarray] = self.dynamic_obstacles

        # ── MISSION STATE MACHINE ─────────────────────────────────────
        # NOTE: dist_to_target is recomputed *after* any active_target
        #       mutation so u_nom always uses the correct goal.
        dist_to_target = np.linalg.norm(self.active_target - self.current_pos)

        if dist_to_target < TARGET_TOLERANCE:
            if self.mission_phase == 'NAVIGATING':
                self.get_logger().info(
                    f'🏁 TARGET REACHED! Precision: {dist_to_target:.3f} m. '
                    f'Initiating vertical ascent to {POST_MISSION_ALTITUDE} m.')
                self.mission_phase = 'ASCENDING'
                # Update only Z; XY stays at the reached waypoint
                self.active_target[2] = POST_MISSION_ALTITUDE
                # Recompute distance to the NEW target before continuing
                dist_to_target = np.linalg.norm(
                    self.active_target - self.current_pos)

            elif self.mission_phase == 'ASCENDING':
                self.get_logger().info(
                    '🚁 ASCENT COMPLETE! Holding position and hovering.')
                self.mission_phase = 'HOVERING'
                self.cmd_pub.publish(Twist())
                return

            elif self.mission_phase == 'HOVERING':
                self.cmd_pub.publish(Twist())
                return
        # ─────────────────────────────────────────────────────────────

        # ── 1. Nominal (CLF) control — proportional toward active target
        u_nom: np.ndarray = CLF_GAIN_KP * (self.active_target - self.current_pos)

        # ── 2. Deadlock resolution (Smooth Tangential Escape) ───────
        current_min_dist = None
        if obstacles:
            dists_xy = np.array([
                np.linalg.norm(self.current_pos[:2] - obs[:2])
                for obs in obstacles
            ])
            idx_near     = int(np.argmin(dists_xy))
            nearest_obs  = obstacles[idx_near]
            current_min_dist  = float(dists_xy[idx_near])

            # Only apply during horizontal navigation; do not perturb a vertical ascent.
            if self.mission_phase == 'NAVIGATING':
                # Start dodging further away to build sideways momentum
                influence_radius = SAFE_DISTANCE_D_S + 2.0 

                if current_min_dist < influence_radius:
                    vec_to_obs = np.array([
                        nearest_obs[0] - self.current_pos[0],
                        nearest_obs[1] - self.current_pos[1],
                        0.0,
                    ])
                    norm_vec = np.linalg.norm(vec_to_obs)
                    
                    if norm_vec > 1e-6:
                        dir_to_obs  = vec_to_obs / norm_vec
                        nom_norm    = np.linalg.norm(u_nom)
                        dir_u_nom   = u_nom / (nom_norm + 1e-6)

                        # How directly are we facing the obstacle? (1.0 = dead center)
                        alignment = np.dot(dir_to_obs, dir_u_nom)

                        # If we are heading generally towards the obstacle's front face
                        if alignment > 0.0:
                            # Create a tangent vector to always sweep around the obstacle
                            tangent = np.array([-dir_to_obs[1], dir_to_obs[0], 0.0])
                            
                            # Calculate a smooth blend based on proximity and alignment
                            proximity_factor = 1.0 - (current_min_dist / influence_radius)
                            intensity = alignment * proximity_factor
                            
                            # Apply the smooth vortex force to guide it around
                            u_nom = u_nom + (tangent * MAX_VELOCITY * intensity * 2.5)

        # ── 3. Cap nominal speed ──────────────────────────────────────
        nom_speed = np.linalg.norm(u_nom)
        if nom_speed > MAX_VELOCITY:
            u_nom = (u_nom / nom_speed) * MAX_VELOCITY

        # ── 4. CBF-QP (2D Cylinder Fix) ───────────────────────────────
        u = cp.Variable(3)
        objective    = cp.Minimize(cp.sum_squares(u - u_nom))
        constraints  = []

        for obs in obstacles:
            dx = self.current_pos[0] - obs[0]
            dy = self.current_pos[1] - obs[1]

            # Treat obstacles as infinite 2D cylinders, NOT 3D spheres!
            # h(x) = distance^2 - safety_radius^2 (XY only)
            h      = (dx**2 + dy**2) - SAFE_DISTANCE_D_S**2
            
            # The gradient only pushes the drone in X and Y. Z is unconstrained!
            grad_h = np.array([2.0*dx, 2.0*dy, 0.0])

            # CBF constraint:  ∇h · u  ≥  −α · h(x)
            constraints.append(grad_h @ u >= -CBF_ALPHA * h)

        prob = cp.Problem(objective, constraints)

        # ── 5. Solve ──────────────────────────────────────────────────
        try:
            # OSQP solver; tighter tolerances help at 20 Hz
            prob.solve(
                solver=cp.OSQP,
                warm_starting=True,
                eps_abs=1e-4,
                eps_rel=1e-4,
                max_iter=4000,
            )
            if u.value is not None:
                u_safe = u.value
            else:
                self.get_logger().warn(
                    '⚠️  QP returned None (infeasible/unbounded). Halting.')
                u_safe = np.zeros(3)
        except Exception as exc:
            self.get_logger().error(f'❌ Solver error: {exc}')
            u_safe = np.zeros(3)

        # ── 6. Publish commands and telemetry ─────────────────────────
        twist = Twist()
        twist.linear.x = float(u_safe[0])
        twist.linear.y = float(u_safe[1])
        twist.linear.z = float(u_safe[2])
        self.cmd_pub.publish(twist)

        # ── PUBLISH TELEMETRY FOR PLOTTER ─────────────────────────────
        self.target_dist_pub.publish(Float32(data=float(dist_to_target)))
        if current_min_dist is not None:
            self.obs_dist_pub.publish(Float32(data=float(current_min_dist)))

        # Throttled status log (skip in HOVERING)
        if self.mission_phase != 'HOVERING':
            self.get_logger().info(
                f'[{self.mission_phase}] '
                f'Goal dist: {dist_to_target:.2f} m | '
                f'Obstacles: {len(obstacles)}',
                throttle_duration_sec=1.0,
            )


# ──────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────

def main(args=None) -> None:
    rclpy.init(args=args)
    node = DynamicCBFController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
