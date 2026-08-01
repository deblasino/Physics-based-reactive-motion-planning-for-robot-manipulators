#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import Float32MultiArray, Header
from sensor_msgs.msg import PointCloud2, PointField 
from tf2_ros import Buffer, TransformListener
from tf2_ros import LookupException, ConnectivityException, ExtrapolationException
import pyrealsense2 as rs
import numpy as np
import open3d as o3d
from ultralytics import YOLO
from scipy.spatial import cKDTree
import struct

# Configuration settings
TARGET_CLASS = "apple"
VOXEL_SIZE = 0.035
TABLE_REMOVE_DIST = 0.06
CAMERA_FRAME = "camera_depth_optical_frame"
ROBOT_BASE_FRAME = "fr3_link0" 

# Spatial limits
MAX_DEPTH_METERS = 1.10  # Max depth cutoff
TARGET_PROTECTION_RADIUS = 0.10 # Protection radius

# Transformation from camera to robot
# Rotation matrix
R_ROBOT_CAMERA = np.array([
    [-1.0,  0.0,  0.0],
    [ 0.0,  0.0, -1.0],
    [ 0.0, -1.0,  0.0]
])
# Position offset
T_ROBOT_CAMERA = np.array([0.05, 1.27, 0.15])

# Homogeneous matrix for Open3D
TRANSFORM_MATRIX = np.eye(4)
TRANSFORM_MATRIX[:3, :3] = R_ROBOT_CAMERA
TRANSFORM_MATRIX[:3, 3] = T_ROBOT_CAMERA

# Tracker settings
OBS_EXCLUSION_RADIUS = 0.12
OBS_PERSISTENCE = 20
OBS_THRESHOLD = 5

class SpatialExclusionTracker:
    def __init__(self, exclusion_radius=0.15, movement_tolerance=0.05, persistence=20, threshold=5):
        self.exclusion_radius = exclusion_radius # Radius within which two points are considered the same object.
        self.movement_tolerance = movement_tolerance # Minimum movement to update position (filters noise).
        self.persistence = persistence # Maximum score a tracker can reach.
        self.threshold = threshold     # Minimum score for an object to be considered "real" and returned in output.
        self.trackers = []             # List of dictionaries representing tracked objects.
        self.next_id = 0               # Incremental ID for each new object.
        self.alpha = 0.2               # Smoothing factor for EMA (Exponential Moving Average).

    def _prune_overlaps(self):
        if not self.trackers: return
        sorted_trackers = sorted(self.trackers, key=lambda x: x['score'], reverse=True)
        survivors = []
        for candidate in sorted_trackers:
            is_overlapping = False
            for accepted in survivors:
                dist = np.linalg.norm(candidate['pos'] - accepted['pos'])
                if dist < self.exclusion_radius:
                    is_overlapping = True
                    break 
            if not is_overlapping:
                survivors.append(candidate)
        self.trackers = survivors

    def update(self, observed_points):
        if len(observed_points) == 0:
            self.trackers.clear()
            return np.array([])

        used_observation_indices = set()
        if self.trackers:
            tracker_positions = np.array([t['pos'] for t in self.trackers])
            tree = cKDTree(observed_points)

            #for each tracker, find the closest observation point within the exclusion radius
            dists, indices = tree.query(tracker_positions, k=1, distance_upper_bound=self.exclusion_radius)
            
            for i, (dist, obs_idx) in enumerate(zip(dists, indices)):
                tracker = self.trackers[i]
                if dist == float('inf'):
                    tracker['score'] -= 2 #if the tracker is not near to any observation point, it is penalized
                else:
                    tracker['score'] = min(tracker['score'] + 1, self.persistence) #if the tracker is near to an observation point, it is rewarded
                    used_observation_indices.add(obs_idx)
                    new_pos = observed_points[obs_idx]
                    movement = np.linalg.norm(new_pos - tracker['pos'])
                    if movement > self.movement_tolerance:
                        # Apply an EMA (Exponential Moving Average): 
                        # NewPos = (20% new data) + (80% previous data).
                        tracker['pos'] = (self.alpha * new_pos) + ((1.0 - self.alpha) * tracker['pos'])

        self.trackers = [t for t in self.trackers if t['score'] > 0]
        self._prune_overlaps()

        if len(self.trackers) > 0:
            current_tracker_positions = np.array([t['pos'] for t in self.trackers])
        else:
            current_tracker_positions = np.empty((0, 3))

        #identify observation points that are not associated to any tracker
        candidates_indices = [i for i in range(len(observed_points)) if i not in used_observation_indices]
        
        #in this way, for a new object , we avoid to create a tracker for each observation point
        for idx in candidates_indices:
            candidate_pos = observed_points[idx]
            if len(current_tracker_positions) > 0:
                dists = np.linalg.norm(current_tracker_positions - candidate_pos, axis=1)
                if np.any(dists < self.exclusion_radius):
                    continue 
            
            self.trackers.append({
                'id': self.next_id,
                'pos': candidate_pos,
                'score': 2 
            })
            self.next_id += 1
            if len(current_tracker_positions) == 0:
                current_tracker_positions = np.array([candidate_pos])
            else:
                current_tracker_positions = np.vstack([current_tracker_positions, candidate_pos])

        stable_positions = []
        for t in self.trackers:
            if t['score'] >= self.threshold:
                stable_positions.append(t['pos'])
        
        return np.array(stable_positions)

class RobotSelfFilter:
    def __init__(self, node_instance):
        self.node = node_instance
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self.node)
        # Robot segments
        self.segments = [
            ('fr3_link0', 'fr3_link1', 0.12),
            ('fr3_link1', 'fr3_link2', 0.12),
            ('fr3_link2', 'fr3_link3', 0.12),
            ('fr3_link3', 'fr3_link4', 0.11),
            ('fr3_link4', 'fr3_link5', 0.11),
            ('fr3_link5', 'fr3_link6', 0.10),
            ('fr3_link6', 'fr3_link7', 0.09),
            ('fr3_link7', 'fr3_hand',  0.09),
        ]
        self.hand_frame = 'fr3_hand'
        self.hand_radius = 0.15
        self.padding = 0.02 # Safety padding

    def get_transform_in_base(self, link_name):
        """ Get link position relative to base """
        try:
            # Find transform
            trans = self.tf_buffer.lookup_transform(ROBOT_BASE_FRAME, link_name, rclpy.time.Time())
            return np.array([trans.transform.translation.x,
                             trans.transform.translation.y,
                             trans.transform.translation.z])
        except (LookupException, ConnectivityException, ExtrapolationException):
            return None

    def filter_cloud_in_robot_frame(self, pcd):
        """ 
        Filter cloud in robot frame.
        Assumes points are already in fr3_link0.
        """
        points = np.asarray(pcd.points)
        if len(points) == 0: return pcd
        mask = np.ones(len(points), dtype=bool)

        # Static base protection (not needed?)
        # Filter points near Z axis and ground
        dist_xy_sq = points[:,0]**2 + points[:,1]**2
        base_mask = (dist_xy_sq > 0.25**2) | (points[:,2] > 0.4)
        mask = mask & base_mask

        # Dynamic link protection
        for link_start, link_end, radius in self.segments:
            pt_start = self.get_transform_in_base(link_start)
            pt_end = self.get_transform_in_base(link_end)
            
            if pt_start is not None and pt_end is not None:
                AB = pt_end - pt_start
                AP = points - pt_start
                ab_sq = np.dot(AB, AB)
                
                if ab_sq > 1e-6:
                    t = np.sum(AP * AB, axis=1) / ab_sq
                    t = np.clip(t, 0.0, 1.0)
                    C = pt_start + t[:, np.newaxis] * AB
                    dist_sq = np.sum((points - C)**2, axis=1)
                    
                    safe_radius_sq = (radius + self.padding) ** 2 
                    mask = mask & (dist_sq > safe_radius_sq)

        # Hand protection
        pt_hand = self.get_transform_in_base(self.hand_frame)
        if pt_hand is not None:
            dist_sq_hand = np.sum((points - pt_hand)**2, axis=1)
            mask = mask & (dist_sq_hand > (self.hand_radius + self.padding)**2)

        return pcd.select_by_index(np.where(mask)[0])

class VisionNode(Node):
    def __init__(self):
        super().__init__('vision_node')
        
        # Publishers
        self.target_pub = self.create_publisher(PoseStamped, '/vision/target_pose', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/vision/obstacles_markers', 10)
        self.obs_data_pub = self.create_publisher(Float32MultiArray, '/vision/obstacles_data', 10)
        self.filtered_cloud_pub = self.create_publisher(PointCloud2, '/vision/filtered_cloud', 10)
        self.target_marker_pub = self.create_publisher(Marker, '/vision/target_marker', 10)

        self.robot_filter = RobotSelfFilter(self)
        self.tracker = SpatialExclusionTracker(
            exclusion_radius=OBS_EXCLUSION_RADIUS,
            persistence=OBS_PERSISTENCE,
            threshold=OBS_THRESHOLD
        )

        self.model = YOLO('yolov8n.pt') 
        self.get_logger().info("YOLO model loaded.")

        # RealSense
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        
        profile = self.pipeline.start(config)
        intr = profile.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
        self.pinhole_camera_intrinsic = o3d.camera.PinholeCameraIntrinsic(
            intr.width, intr.height, intr.fx, intr.fy, intr.ppx, intr.ppy)
        
        self.align = rs.align(rs.stream.color)
        self.timer = self.create_timer(1.0/15.0, self.process_frame)
        self.get_logger().info("Vision Node Ready. Filtering active.")

    def transform_point_np(self, point_cam):
        """ Transforms a single point [x,y,z] or N*3 array """
        p_rob = np.dot(R_ROBOT_CAMERA, point_cam) + T_ROBOT_CAMERA
        return p_rob

    def create_cloud_msg(self, pcd):
        points = np.asarray(pcd.points)
        if len(points) == 0: return None

        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        # Use robot frame
        header.frame_id = ROBOT_BASE_FRAME 

        fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        cloud_data = points.astype(np.float32).tobytes()

        return PointCloud2(
            header=header, height=1, width=len(points), is_dense=False,
            is_bigendian=False, fields=fields, point_step=12, row_step=12 * len(points),
            data=cloud_data
        )

    def process_frame(self):
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()
        if not depth_frame or not color_frame: return

        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())

        # Target detection with YOLO
        results = self.model(color_image, verbose=False)
        target_pos_robot = None
        target_msg = None
        
        for r in results:
            boxes = r.boxes
            for box in boxes:
                if self.model.names[int(box.cls[0])] == TARGET_CLASS:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    dist = depth_frame.get_distance(cx, cy)
                    
                    # Check max distance
                    if 0.1 < dist < MAX_DEPTH_METERS: 
                        depth_intrin = depth_frame.profile.as_video_stream_profile().intrinsics
                        p_cam = rs.rs2_deproject_pixel_to_point(depth_intrin, [cx, cy], dist)
                        
                        target_pos_robot = self.transform_point_np(np.array(p_cam))
                        
                        target_msg = PoseStamped()
                        target_msg.header.frame_id = ROBOT_BASE_FRAME
                        target_msg.header.stamp = self.get_clock().now().to_msg()
                        target_msg.pose.position.x = target_pos_robot[0]
                        target_msg.pose.position.y = target_pos_robot[1]
                        target_msg.pose.position.z = target_pos_robot[2]
                        target_msg.pose.orientation.w = 1.0
                        
                        # Publish target marker
                        tm = Marker()
                        tm.header.frame_id = ROBOT_BASE_FRAME
                        tm.header.stamp = self.get_clock().now().to_msg()
                        tm.ns = "vmc_target"
                        tm.id = 999; tm.type = Marker.SPHERE; tm.action = Marker.ADD
                        tm.pose.position.x = target_pos_robot[0]
                        tm.pose.position.y = target_pos_robot[1]
                        tm.pose.position.z = target_pos_robot[2]
                        tm.scale.x = 0.08; tm.scale.y = 0.08; tm.scale.z = 0.08
                        tm.color.a = 1.0; tm.color.g = 1.0 
                        self.target_marker_pub.publish(tm)
                        self.target_pub.publish(target_msg)

        # Process point cloud
        img_depth = o3d.geometry.Image(depth_image)
        img_color = o3d.geometry.Image(color_image)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            img_color, img_depth, convert_rgb_to_intensity=False)
        pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
            rgbd, self.pinhole_camera_intrinsic)
        
        # Downsample
        pcd = pcd.voxel_down_sample(voxel_size=VOXEL_SIZE)
        
        # Filter distant points
        # Using numpy for speed
        pts = np.asarray(pcd.points)
        if len(pts) > 0:
            # Z is depth
            mask_dist = pts[:, 2] < MAX_DEPTH_METERS 
            pcd = pcd.select_by_index(np.where(mask_dist)[0])

        # Transform to robot frame
        pcd.transform(TRANSFORM_MATRIX)

        # Filter robot self and table
        pcd = self.robot_filter.filter_cloud_in_robot_frame(pcd)

        # Remove target from obstacle cloud
        if target_pos_robot is not None and pcd.has_points():
            pts_rob = np.asarray(pcd.points)
            # Calculate distance to target
            dists = np.linalg.norm(pts_rob - target_pos_robot, axis=1)
            # Filter matches
            mask_target = dists > TARGET_PROTECTION_RADIUS
            pcd = pcd.select_by_index(np.where(mask_target)[0])

        # Remove table plane
        if len(pcd.points) > 50:
            plane_model, inliers = pcd.segment_plane(distance_threshold=TABLE_REMOVE_DIST, ransac_n=3, num_iterations=1000)
            [a, b, c, d] = plane_model
            # Check vertical alignment
            if abs(c) > 0.8: 
                pcd = pcd.select_by_index(inliers, invert=True)
                
        # Noise removal
        if len(pcd.points) > 0:
            # Statistical outlier removal
            pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=1.0)
            
            # Radius outlier removal
            # nb_points=10, radius=0.10
            cl, ind = pcd.remove_radius_outlier(nb_points=10, radius=0.10)
            pcd = pcd.select_by_index(ind)

        # Publish output
        
        # Publish filtered cloud
        if pcd.has_points():
            self.filtered_cloud_pub.publish(self.create_cloud_msg(pcd))

            # Track obstacles
            points_rob = np.asarray(pcd.points)
            stable_obs_rob = self.tracker.update(points_rob)
            
            # Publish markers
            marker_array = MarkerArray()
            obs_data_list = []
            
            for i, p_rob in enumerate(stable_obs_rob):
                marker = Marker()
                marker.header.frame_id = ROBOT_BASE_FRAME
                marker.header.stamp = self.get_clock().now().to_msg()
                marker.ns = "vmc_obstacles"
                marker.id = i
                marker.type = Marker.SPHERE; marker.action = Marker.ADD
                marker.pose.position.x = p_rob[0]
                marker.pose.position.y = p_rob[1]
                marker.pose.position.z = p_rob[2]
                
                # Visual size
                visual_size = 0.06
                marker.scale.x = visual_size; marker.scale.y = visual_size; marker.scale.z = visual_size
                marker.color.a = 0.9; marker.color.r = 1.0; marker.color.g = 0.0; marker.color.b = 0.0
                marker.lifetime = rclpy.duration.Duration(seconds=0.2).to_msg()
                marker_array.markers.append(marker)
                
                obs_data_list.extend([p_rob[0], p_rob[1], p_rob[2], 0.03]) # Radius 0.03
            
            self.marker_pub.publish(marker_array)
            
            d_msg = Float32MultiArray()
            d_msg.data = obs_data_list
            self.obs_data_pub.publish(d_msg)

    def __del__(self):
        self.pipeline.stop()

def main(args=None):
    rclpy.init(args=args)
    node = VisionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
