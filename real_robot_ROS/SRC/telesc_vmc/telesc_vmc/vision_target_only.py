#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from visualization_msgs.msg import Marker
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformListener
import pyrealsense2 as rs
import numpy as np
from ultralytics import YOLO
import sys

# ==========================================
# CONFIGURATION
# ==========================================
TARGET_CLASS = "apple" # Mantenuto configurazione originale
CAMERA_FRAME = "camera_depth_optical_frame"
ROBOT_BASE_FRAME = "fr3_link0" 

# Parametri logic da vision_node_no_yolo
MAX_DEPTH_METERS = 1.10 

# Transformation from camera to robot
# (Identica in entrambi i file)
R_ROBOT_CAMERA = np.array([
    [-1.0,  0.0,  0.0],
    [ 0.0,  0.0, -1.0],
    [ 0.0, -1.0,  0.0]
])
T_ROBOT_CAMERA = np.array([0.05, 1.27, 0.15])

# Homogeneous matrix for transformation calculation
TRANSFORM_MATRIX = np.eye(4)
TRANSFORM_MATRIX[:3, :3] = R_ROBOT_CAMERA
TRANSFORM_MATRIX[:3, 3] = T_ROBOT_CAMERA

class VisionTargetNode(Node):
    def __init__(self):
        super().__init__('vision_target_only')

        # --- Publishers ---
        # Mantengo i topic originali per compatibilità con il sistema VMC
        self.target_pub = self.create_publisher(PoseStamped, '/vision/target_pose', 10)
        self.marker_pub = self.create_publisher(Marker, '/vision/target_marker', 10)
        
        # --- RealSense Setup ---
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        
        self.align_to = rs.stream.color
        self.align = rs.align(self.align_to)

        self.get_logger().info("Avvio stream RealSense...")
        try:
            self.profile = self.pipeline.start(self.config)
        except Exception as e:
            self.get_logger().error(f"Impossibile avviare RealSense: {e}")
            sys.exit(1)
        
        # --- YOLO Model ---
        self.get_logger().info("Caricamento modello YOLO...")
        # Usa yolov8n.pt come da logica di vision_node_no_yolo
        self.model = YOLO("yolov8n.pt") 

        # Timer loop (30 Hz)
        self.timer = self.create_timer(1.0/30.0, self.loop)
        self.get_logger().info("Nodo vision_target_only avviato (Logic updated + Print Pos).")

    def transform_point_np(self, point_cam):
        """ Transforms a single point [x,y,z] """
        # Implementazione identica a vision_node_no_yolo
        p_rob = np.dot(R_ROBOT_CAMERA, point_cam) + T_ROBOT_CAMERA
        return p_rob

    def loop(self):
        try:
            frames = self.pipeline.wait_for_frames(timeout_ms=5000)
            aligned_frames = self.align.process(frames)
            
            color_frame = aligned_frames.get_color_frame()
            depth_frame = aligned_frames.get_depth_frame()
            
            if not color_frame or not depth_frame:
                return

            # Conversione in numpy
            color_image = np.asanyarray(color_frame.get_data())
            
            # --- YOLO Inference (Logica da vision_node_no_yolo) ---
            results = self.model(color_image, verbose=False)
            
            for r in results:
                boxes = r.boxes
                for box in boxes:
                    # Controllo classe
                    if self.model.names[int(box.cls[0])] == TARGET_CLASS:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                        
                        # Ottieni distanza
                        dist = depth_frame.get_distance(cx, cy)
                        
                        # Check max distance (Logica aggiornata: 0.1 < dist < 1.10)
                        if 0.1 < dist < MAX_DEPTH_METERS:
                            # Deproiezione
                            depth_intrin = depth_frame.profile.as_video_stream_profile().get_intrinsics()
                            p_cam = rs.rs2_deproject_pixel_to_point(depth_intrin, [cx, cy], dist)
                            
                            # Trasformazione
                            target_pos_robot = self.transform_point_np(np.array(p_cam))
                            
                            # --- STAMPA POSIZIONE ---
                            self.get_logger().info(f"Target rilevato a: X={target_pos_robot[0]:.3f}, Y={target_pos_robot[1]:.3f}, Z={target_pos_robot[2]:.3f}")

                            # Creazione Messaggio PoseStamped
                            target_msg = PoseStamped()
                            target_msg.header.frame_id = ROBOT_BASE_FRAME
                            target_msg.header.stamp = self.get_clock().now().to_msg()
                            target_msg.pose.position.x = target_pos_robot[0]
                            target_msg.pose.position.y = target_pos_robot[1]
                            target_msg.pose.position.z = target_pos_robot[2]
                            target_msg.pose.orientation.w = 1.0
                            
                            # Creazione Marker (Logica visuale aggiornata)
                            tm = Marker()
                            tm.header.frame_id = ROBOT_BASE_FRAME
                            tm.header.stamp = self.get_clock().now().to_msg()
                            tm.ns = "vmc_target"
                            tm.id = 999
                            tm.type = Marker.SPHERE
                            tm.action = Marker.ADD
                            tm.pose.position.x = target_pos_robot[0]
                            tm.pose.position.y = target_pos_robot[1]
                            tm.pose.position.z = target_pos_robot[2]
                            tm.scale.x = 0.08 # Aggiornato a 0.08
                            tm.scale.y = 0.08
                            tm.scale.z = 0.08
                            tm.color.a = 1.0
                            tm.color.g = 1.0 # Verde
                            tm.color.r = 0.0
                            tm.color.b = 0.0
                            
                            # Pubblicazione sui topic originali
                            self.marker_pub.publish(tm)
                            self.target_pub.publish(target_msg)
                            
                            # Break dopo il primo target valido trovato
                            return 

        except Exception as e:
            self.get_logger().error(f"Error in loop: {e}")

    def stop(self):
        self.pipeline.stop()

def main(args=None):
    rclpy.init(args=args)
    node = VisionTargetNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()