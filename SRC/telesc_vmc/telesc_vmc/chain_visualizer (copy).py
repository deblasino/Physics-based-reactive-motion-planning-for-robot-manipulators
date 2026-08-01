
    
    
    
    
    
    
    
    
    #!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point

class ChainVisualizer(Node):
    """
    Node responsible for visualizing the chain of points in RViz.
    It subscribes to raw point data and publishes a Marker.
    """
    def __init__(self):
        super().__init__('chain_visualizer_node')
        
        # Subscribe to raw data coming from the Julia simulation/node.
        self.sub = self.create_subscription(
            Float64MultiArray, 
            '/vmc/chain_raw_points', 
            self.callback, 
            10
        )
        
        self.marker_pub = self.create_publisher(Marker, '/vmc_chain_marker', 10)
        self.get_logger().info("Chain Visualizer started. Waiting for raw point vector...")

    def callback(self, msg):
        """
        Callback function invoked when a message is received.
        Expected format: [x1, y1, z1, x2, y2, z2, ...] (Pure geometry)
        """
        data = msg.data
        
        # Check if we have at least one point (3 floats)
        if len(data) < 3:
            return

        marker = Marker()
        marker.header.frame_id = "fr3_link0"
        
        # --- MODIFICA: Usa il tempo attuale del nodo ---
        # Dato che non riceviamo timestamp nel vettore dati, usiamo "Now"
        marker.header.stamp = self.get_clock().now().to_msg()
        
        marker.ns = "vmc_chain"
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        
        # Scala della linea (spessore)
        marker.scale.x = 0.015 
        
        # Colore (Ciano)
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 1.0
        marker.color.a = 1.0

        # --- MODIFICA: Il loop parte da 0 ---
        # Iteriamo su tutto il vettore a gruppi di 3 (x, y, z)
        for i in range(0, len(data), 3):
            # Assicuriamoci che ci sia una tripletta completa
            if i + 2 < len(data):
                p = Point()
                p.x = float(data[i])
                p.y = float(data[i+1])
                p.z = float(data[i+2])
                marker.points.append(p)

        self.marker_pub.publish(marker)

def main(args=None):
    rclpy.init(args=args)
    node = ChainVisualizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
   
    
    # Destroy the node explicitly (optional but good practice)
    node.destroy_node()
    
    # Shutdown the ROS 2 client library
    rclpy.shutdown()

if __name__ == '__main__':
    # Entry point of the script
    main()
