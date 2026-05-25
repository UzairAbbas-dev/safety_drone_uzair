#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan

import numpy as np
import cvxpy as cp
import math

# =====================================================================
# ⚙️ SYSTEM CONFIGURATION & TUNING PARAMETERS
# =====================================================================

# 1. System Goals
TARGET_POSITION = np.array([100.0, 0.0, 1.5]) # Target destination [X, Y, Z]
TARGET_TOLERANCE = 0.02                      # Stop exactly here (2 cm accuracy)
POST_MISSION_ALTITUDE = 5.0                  # Altitude to climb to after reaching target

# 2. CBF/CLF Tuning Parameters
SAFE_DISTANCE_D_S = 0.75       # Safe distance boundary from obstacle center
CBF_ALPHA = 3.0                # CBF aggression (higher = harder braking)
CLF_GAIN_KP = 1.5              # CLF proportional gain (speed to target)
MAX_VELOCITY = 2.0             # Maximum allowed speed limit

# 3. Sensor Parameters
LIDAR_CLUSTER_RADIUS = 0.5     # Radius to group lidar points into a single obstacle

# =====================================================================

class DynamicCBFController(Node):
    def __init__(self):
        super().__init__('dynamic_cbf_controller')
        
        # Publishers and Subscribers
        self.cmd_pub = self.create_publisher(Twist, '/model/simple_drone/cmd_vel', 10)
        self.odom_sub = self.create_subscription(Odometry, '/model/simple_drone/odometry', self.odom_callback, 10)
        self.scan_sub = self.create_subscription(LaserScan, '/scan', self.scan_callback, qos_profile_sensor_data)
        
        # Control Loop running at 20 Hz
        self.timer = self.create_timer(0.05, self.control_loop)
        
        # Internal State & Mission Phases
        self.current_pos = None
        self.current_yaw = 0.0
        self.dynamic_obstacles = [] 
        
        # Active target that can be updated during the mission
        self.active_target = TARGET_POSITION.copy()
        self.mission_phase = 'NAVIGATING' # Phases: NAVIGATING -> ASCENDING -> HOVERING
        
        self.get_logger().info('✅ Dynamic CLF-CBF-QP Controller Active. Real-Time Lidar Engaged.')

    def odom_callback(self, msg):
        self.current_pos = np.array([
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            msg.pose.pose.position.z
        ])
        
        # Extract Yaw from Quaternion
        q = msg.pose.pose.orientation
        t3 = +2.0 * (q.w * q.z + q.x * q.y)
        t4 = +1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.current_yaw = math.atan2(t3, t4)

    def scan_callback(self, msg):
        if self.current_pos is None:
            return

        # 1. Filter valid Lidar ranges
        ranges = np.array(msg.ranges)
        angles = msg.angle_min + np.arange(len(ranges)) * msg.angle_increment
        
        valid = np.isfinite(ranges) & (ranges > msg.range_min) & (ranges < msg.range_max)
        ranges = ranges[valid]
        angles = angles[valid]

        if len(ranges) == 0:
            self.dynamic_obstacles = []
            return

        # 2. Convert Polar (Lidar) to Cartesian (Local Drone Frame)
        bx = ranges * np.cos(angles)
        by = ranges * np.sin(angles)

        # 3. Rotate and Translate to Global Frame using Odometry
        cy = np.cos(self.current_yaw)
        sy = np.sin(self.current_yaw)
        
        wx = cy * bx - sy * by + self.current_pos[0]
        wy = sy * bx + cy * by + self.current_pos[1]
        
        pts = np.stack([wx, wy], axis=1)

        # 4. Cluster the points into distinct obstacles
        clusters = []
        used = np.zeros(len(pts), dtype=bool)

        for i in range(len(pts)):
            if used[i]:
                continue
            d = np.linalg.norm(pts - pts[i], axis=1)
            mask = d < LIDAR_CLUSTER_RADIUS
            center = pts[mask].mean(axis=0)
            clusters.append(center)
            used[mask] = True

        self.dynamic_obstacles = clusters

    def control_loop(self):
        if self.current_pos is None:
            return

        # 1. CLF: Calculate Nominal Control based on ACTIVE target
        dist_to_target = np.linalg.norm(self.active_target - self.current_pos)
        
        # --- MISSION STATE MACHINE ---
        if dist_to_target < TARGET_TOLERANCE:
            if self.mission_phase == 'NAVIGATING':
                self.get_logger().info(f'🏁 TARGET REACHED! Precision: {dist_to_target:.3f}m. Initiating vertical ascent to {POST_MISSION_ALTITUDE}m.')
                self.mission_phase = 'ASCENDING'
                self.active_target[2] = POST_MISSION_ALTITUDE
                # Let the loop continue so it generates the upward velocity
                
            elif self.mission_phase == 'ASCENDING':
                self.get_logger().info('🚁 ASCENT COMPLETE! Holding position and hovering.')
                self.mission_phase = 'HOVERING'
                self.cmd_pub.publish(Twist()) 
                return
                
            elif self.mission_phase == 'HOVERING':
                self.cmd_pub.publish(Twist()) 
                return
        # -----------------------------

        u_nom = CLF_GAIN_KP * (self.active_target - self.current_pos)
        
        # -- DEADLOCK RESOLUTION (Tangential Escape) --
        if self.dynamic_obstacles:
            dists = [np.linalg.norm(self.current_pos[:2] - obs) for obs in self.dynamic_obstacles]
            nearest_obs = self.dynamic_obstacles[np.argmin(dists)]
            min_dist = np.min(dists)

            if min_dist < SAFE_DISTANCE_D_S + 1.0: 
                vec_to_obs = np.array([nearest_obs[0] - self.current_pos[0], nearest_obs[1] - self.current_pos[1], 0.0])
                dir_to_obs = vec_to_obs / (np.linalg.norm(vec_to_obs) + 1e-6)
                dir_u_nom = u_nom / (np.linalg.norm(u_nom) + 1e-6)
                
                if np.dot(dir_to_obs, dir_u_nom) > 0.85:
                    tangent = np.array([-dir_to_obs[1], dir_to_obs[0], 0.0])
                    u_nom += tangent * MAX_VELOCITY
        # ---------------------------------------------

        # Cap nominal velocity
        if np.linalg.norm(u_nom) > MAX_VELOCITY:
            u_nom = (u_nom / np.linalg.norm(u_nom)) * MAX_VELOCITY

        # 2. Setup Quadratic Program (QP)
        u = cp.Variable(3)
        objective = cp.Minimize(cp.sum_squares(u - u_nom))
        constraints = []
        
        # 3. CBF Constraints based on Lidar Clusters
        for obs in self.dynamic_obstacles:
            dx = self.current_pos[0] - obs[0]
            dy = self.current_pos[1] - obs[1]
            
            # h(x) = distance^2 - safety_radius^2
            h = (dx**2 + dy**2) - SAFE_DISTANCE_D_S**2
            grad_h = np.array([2*dx, 2*dy, 0.0])
            
            # CBF Constraint: grad_h * u >= -alpha * h
            constraints.append(grad_h @ u >= -CBF_ALPHA * h)
            
        prob = cp.Problem(objective, constraints)
        
        # 4. Solve QP
        try:
            prob.solve(solver=cp.OSQP)
            if u.value is not None:
                u_safe = u.value
            else:
                self.get_logger().warn('⚠️ QP Infeasible! Halting to prevent crash.')
                u_safe = np.zeros(3)
        except Exception as e:
            self.get_logger().error(f'❌ Solver Error: {e}')
            u_safe = np.zeros(3)
            
        # 5. Publish Commands
        twist = Twist()
        twist.linear.x = u_safe[0]
        twist.linear.y = u_safe[1]
        twist.linear.z = u_safe[2]
        self.cmd_pub.publish(twist)
        
        # Clean Professional Logging (Only prints during active movement)
        if self.mission_phase != 'HOVERING':
            self.get_logger().info(f'[{self.mission_phase}] Goal Dist: {dist_to_target:.2f}m | Active Obstacles: {len(self.dynamic_obstacles)}', throttle_duration_sec=1.0)

def main(args=None):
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
