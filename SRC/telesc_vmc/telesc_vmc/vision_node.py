#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Point
from visualization_msgs.msg import Marker, MarkerArray
from sensor_msgs.msg import Image       # <--- NUOVO: Per pubblicare l'immagine
from cv_bridge import CvBridge          # <--- NUOVO: Per convertire da OpenCV a ROS
import pyrealsense2 as rs
import numpy as np
import cv2
from ultralytics import YOLO

# --- PARAMETRI CONFIGURAZIONE ---
CONFIDENCE_THRESHOLD = 0.5
TARGET_CLASSES = {"apple", "bottle"}
OBSTACLE_CLASS = "cup"

# --- PARAMETRI CALIBRAZIONE ---
# Offset Camera rispetto a fr3_link0 (base robot)
OFFSET_X = 0.05
OFFSET_Y = 1.27
OFFSET_Z = 0.15

# Matrice di Rotazione
R_ROBOT_CAMERA = np.array([
    [-1.0,  0.0,  0.0],
    [ 0.0,  0.0, -1.0],
    [ 0.0, -1.0,  0.0]
])

T_ROBOT_CAMERA = np.array([OFFSET_X, OFFSET_Y, OFFSET_Z])

class VisionSender(Node):
    def __init__(self):
        super().__init__('vision_sender_node')
        
        # --- PUBLISHERS ---
        # 1. Pose del target (per il robot)
        self.target_pub = self.create_publisher(PoseStamped, '/vision/target_pose', 10)
        
        # 2. Marker Ostacoli (sfera rossa)
        self.obstacles_pub = self.create_publisher(MarkerArray, '/vision/obstacles_markers', 10)
        
        # 3. Marker Target (sfera verde)
        self.target_marker_pub = self.create_publisher(Marker, '/vision/target_marker', 10)
        
        # 4. Feed Video YOLO (Immagine annotata) <--- NUOVO
        self.image_pub = self.create_publisher(Image, '/vision/yolo_feed', 10)
        
        # --- INIT TOOLS ---
        self.bridge = CvBridge() # <--- NUOVO
        
        # Init Realsense
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        self.pipeline.start(config)
        self.align = rs.align(rs.stream.color)
        
        # Init YOLO
        self.model = YOLO('yolov8n.pt') 
        
        self.timer = self.create_timer(1.0/30.0, self.vision_loop)
        self.get_logger().info("Nodo Visione Avviato: Video su /vision/yolo_feed, Target su /vision/target_pose")

    def transform_to_robot_frame(self, point_3d):
        """
        Applica la trasformazione: P_robot = R * P_cam + T
        """
        p_cam = np.array(point_3d)
        p_rob = R_ROBOT_CAMERA @ p_cam + T_ROBOT_CAMERA
        return p_rob

    def vision_loop(self):
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()
        
        if not depth_frame or not color_frame:
            return

        img = np.asanyarray(color_frame.get_data())
        
        # Esegue YOLO
        results = self.model(img, verbose=False)
        intrinsics = depth_frame.profile.as_video_stream_profile().intrinsics

        # --- 1. PUBBLICAZIONE IMMAGINE ANNOTATA ---
        # results[0].plot() restituisce l'immagine con i box disegnati
        annotated_frame = results[0].plot()
        try:
            # Converte da OpenCV (BGR) a ROS Image message
            image_message = self.bridge.cv2_to_imgmsg(annotated_frame, encoding="bgr8")
            self.image_pub.publish(image_message)
        except Exception as e:
            self.get_logger().error(f"Errore conversione immagine: {e}")

        # --- 2. ESTRAZIONE COORDINATE E MARKERS ---
        target_msg = None
        marker_array = MarkerArray()
        obs_id = 0
        target_frame_id = "fr3_link0" # Frame base del robot

        for r in results:
            boxes = r.boxes
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                label = self.model.names[cls_id]

                if conf < CONFIDENCE_THRESHOLD:
                    continue
                
                # Calcolo posizione 3D nel frame ottico camera
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                dist = depth_frame.get_distance(cx, cy)
                if dist <= 0: continue
                
                point_3d_cam = rs.rs2_deproject_pixel_to_point(intrinsics, [cx, cy], dist)
                
                # Trasformazione nel frame Robot
                p_rob = self.transform_to_robot_frame(point_3d_cam)
                pos_x, pos_y, pos_z = p_rob[0], p_rob[1], p_rob[2]

                if label in TARGET_CLASSES:
                    # A. Messaggio Pose per controllo
                    target_msg = PoseStamped()
                    target_msg.header.stamp = self.get_clock().now().to_msg()
                    target_msg.header.frame_id = target_frame_id 
                    target_msg.pose.position.x = pos_x
                    target_msg.pose.position.y = pos_y
                    target_msg.pose.position.z = pos_z
                    target_msg.pose.orientation.w = 1.0 

                    # B. Visualizzazione Sfera Verde
                    tm = Marker()
                    tm.header.frame_id = target_frame_id
                    tm.header.stamp = self.get_clock().now().to_msg()
                    tm.ns = "target_vis"
                    tm.id = 999
                    tm.type = Marker.SPHERE
                    tm.action = Marker.ADD
                    tm.pose.position.x = pos_x
                    tm.pose.position.y = pos_y
                    tm.pose.position.z = pos_z
                    tm.pose.orientation.w = 1.0
                    tm.scale.x = 0.05; tm.scale.y = 0.05; tm.scale.z = 0.05 
                    tm.color.a = 1.0; tm.color.r = 0.0; tm.color.g = 1.0; tm.color.b = 0.0 # Verde
                    
                    self.target_marker_pub.publish(tm)

                elif label == OBSTACLE_CLASS:
                    # C. Marker Ostacolo (Rosso)
                    marker = Marker()
                    marker.header.frame_id = target_frame_id
                    marker.header.stamp = self.get_clock().now().to_msg()
                    marker.ns = "obstacles"
                    marker.id = obs_id
                    marker.type = Marker.SPHERE
                    marker.action = Marker.ADD
                    marker.pose.position.x = pos_x
                    marker.pose.position.y = pos_y
                    marker.pose.position.z = pos_z
                    marker.scale.x = 0.1; marker.scale.y = 0.1; marker.scale.z = 0.1
                    marker.color.a = 1.0; marker.color.r = 1.0; marker.color.g = 0.0; marker.color.b = 0.0 # Rosso
                    marker_array.markers.append(marker)
                    obs_id += 1

        # Pubblica Target (se trovato)
        if target_msg:
            self.target_pub.publish(target_msg)
        
        # Pubblica Array Ostacoli
        self.obstacles_pub.publish(marker_array)

    def __del__(self):
        self.pipeline.stop()

def main(args=None):
    rclpy.init(args=args)
    node = VisionSender()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
