#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import Float32MultiArray
from mocap4r2_msgs.msg import RigidBodies 
import numpy as np
from scipy.spatial.transform import Rotation as R

# ================= CALIBRAZIONE ROBOT <-> OPTITRACK =================
R_ROBOT_OPTI = np.array([
    [0.0, -1.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0]
])

# Tieni la tua calibrazione
T_ROBOT_OPTI = np.array([-1.45947386, 0.1033328, -0.99788904])
# ====================================================================

# ================= GEOMETRIA LOCALE REPULSORI =======================
# Dimensioni: 23x23x30 cm
BOX_WIDTH = 0.23
BOX_DEPTH = 0.23
BOX_HEIGHT = 0.30

dx = BOX_WIDTH / 2.0  # 0.115
dy = BOX_DEPTH / 2.0  # 0.115
dz = BOX_HEIGHT / 2.0 # 0.150

# ESATTAMENTE 6 PUNTI: Uno per ogni faccia
LOCAL_REPULSORS_BOX = [
    [ dx, 0.0, 0.0],  # Fronte
    [-dx, 0.0, 0.0],  # Retro
    [0.0,  dy, 0.0],  # Sinistra
    [0.0, -dy, 0.0],  # Destra
    [0.0, 0.0,  dz],  # Sopra
    [0.0, 0.0, -dz]   # Sotto
]

# Sbarra
dy_bar = 0.65 / 2.0
LOCAL_REPULSORS_BAR = [
    [0.0, 0.0,  dy_bar],
    [0.0, 0.0,  dy_bar / 2.0],
    [0.0, 0.0,  0.0],
    [0.0, 0.0, -dy_bar / 2.0],
    [0.0, 0.0, -dy_bar]
]

# Associa i modelli agli ID o Nomi che usi in Motive
RIGID_BODY_MODELS = {
    "Obstacle_Box_1": LOCAL_REPULSORS_BOX,
    "355": LOCAL_REPULSORS_BOX,    # Scatola 1
    "353.0": LOCAL_REPULSORS_BOX,
    "356": LOCAL_REPULSORS_BOX,    # Scatola 2
    "352.0": LOCAL_REPULSORS_BOX,
    "351": LOCAL_REPULSORS_BAR,
    "351.0": LOCAL_REPULSORS_BAR,
}

DEFAULT_RADIUS = 0.03 
# ====================================================================

class OptiTrackBridge(Node):
    def __init__(self):
        super().__init__('optitrack_bridge_node')

        self.create_subscription(
            RigidBodies,
            '/rigid_bodies',
            self.callback_rigid_bodies,
            10
        )

        self.obs_data_pub = self.create_publisher(Float32MultiArray, '/vmc/obstacles', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/vmc/obstacles_debug', 10)

        self.get_logger().info("OptiTrack Bridge Started.")

    def transform_point(self, point_local, rotation_matrix_body, position_body):
        # 1. Local -> OptiTrack Global
        p_opti = np.dot(rotation_matrix_body, np.array(point_local)) + position_body
        # 2. OptiTrack Global -> Robot Frame
        p_rob = np.dot(R_ROBOT_OPTI, p_opti) + T_ROBOT_OPTI
        return p_rob

    def callback_rigid_bodies(self, msg):
        obs_data_list = []
        marker_array = MarkerArray()
        marker_id = 0

        if not hasattr(msg, 'rigidbodies'):
             return

        for body in msg.rigidbodies:
            # Se l'ID non è nella nostra lista, lo ignoriamo per evitare errori
            if body.rigid_body_name not in RIGID_BODY_MODELS:
                continue

            # --- 1. Calcoli Matematici ---
            pos_opti = np.array([body.pose.position.x, body.pose.position.y, body.pose.position.z])
            quat_opti = [body.pose.orientation.x, body.pose.orientation.y, body.pose.orientation.z, body.pose.orientation.w]
            
            r_body = R.from_quat(quat_opti)
            rot_matrix_body = r_body.as_matrix()

            # Matrice di rotazione totale per orientare il cubo
            rot_matrix_total = np.dot(R_ROBOT_OPTI, rot_matrix_body)
            quat_total = R.from_matrix(rot_matrix_total).as_quat()
            
            # Centro dell'oggetto nel frame robot
            center_rob = self.transform_point([0,0,0], rot_matrix_body, pos_opti)

            # --- 2. Disegna il CUBO ESTETICO (Visual Box) ---
            box_marker = Marker()
            box_marker.header.frame_id = "fr3_link0"
            box_marker.header.stamp = self.get_clock().now().to_msg()
            box_marker.ns = "visual_box"
            box_marker.id = marker_id
            marker_id += 1
            box_marker.type = Marker.CUBE
            box_marker.action = Marker.ADD
            
            box_marker.pose.position.x = center_rob[0]
            box_marker.pose.position.y = center_rob[1]
            box_marker.pose.position.z = center_rob[2]
            
            box_marker.pose.orientation.x = quat_total[0]
            box_marker.pose.orientation.y = quat_total[1]
            box_marker.pose.orientation.z = quat_total[2]
            box_marker.pose.orientation.w = quat_total[3]
            
            # Dimensioni Esatte Scatola
            box_marker.scale.x = BOX_WIDTH
            box_marker.scale.y = BOX_DEPTH
            box_marker.scale.z = BOX_HEIGHT
            
            # Colore Ciano Semitrasparente
            box_marker.color.a = 0.6
            box_marker.color.r = 0.0
            box_marker.color.g = 1.0
            box_marker.color.b = 1.0
            
            box_marker.lifetime = rclpy.duration.Duration(seconds=0.1).to_msg()
            marker_array.markers.append(box_marker)

            # --- 3. Disegna le SFERE (Repulsori Funzionali) ---
            # Recupera i punti specifici per questo oggetto (6 per le scatole)
            points_local = RIGID_BODY_MODELS[body.rigid_body_name]
            
            for p_local in points_local:
                # Trasforma punto locale -> robot
                p_rob = self.transform_point(p_local, rot_matrix_body, pos_opti)
                
                # Aggiungi al vettore dati per il controllo
                obs_data_list.extend([p_rob[0], p_rob[1], p_rob[2], DEFAULT_RADIUS])

                # Marker Sfera Arancione
                marker = Marker()
                marker.header.frame_id = "fr3_link0"
                marker.header.stamp = self.get_clock().now().to_msg()
                marker.ns = "vmc_obs"
                marker.id = marker_id
                marker_id += 1
                marker.type = Marker.SPHERE
                marker.action = Marker.ADD
                
                marker.pose.position.x = p_rob[0]
                marker.pose.position.y = p_rob[1]
                marker.pose.position.z = p_rob[2]
                
                marker.scale.x = DEFAULT_RADIUS * 2
                marker.scale.y = DEFAULT_RADIUS * 2
                marker.scale.z = DEFAULT_RADIUS * 2
                
                marker.color.a = 1.0
                marker.color.r = 1.0
                marker.color.g = 0.5
                marker.color.b = 0.0
                
                marker.lifetime = rclpy.duration.Duration(seconds=0.1).to_msg()
                marker_array.markers.append(marker)

        # Pubblica tutto
        if obs_data_list:
            d_msg = Float32MultiArray()
            d_msg.data = obs_data_list
            self.obs_data_pub.publish(d_msg)
            self.marker_pub.publish(marker_array)

def main(args=None):
    rclpy.init(args=args)
    node = OptiTrackBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
