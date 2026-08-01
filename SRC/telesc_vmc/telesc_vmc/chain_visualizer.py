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
        # Initialize the node with the name 'chain_visualizer_node'
        super().__init__('chain_visualizer_node')
        
        # Subscribe to raw data coming from the Julia simulation/node.
        # The topic is '/vmc/chain_raw_points' and message type is Float64MultiArray.
        self.sub = self.create_subscription(
            Float64MultiArray, 
            '/vmc/chain_raw_points', 
            self.callback, 
            10
        )
        
        # Initialize the publisher for the graphical Marker to be shown in RViz.
        # The topic is '/vmc_chain_marker'.
        self.marker_pub = self.create_publisher(Marker, '/vmc_chain_marker', 10)
        
        # Log a message indicating the node has started and is waiting for data.
        self.get_logger().info("Chain Visualizer started. Waiting for data from Julia...")

    def callback(self, msg):
        """
        Callback function invoked when a message is received.
        Expected format: [sec, nsec, x1, y1, z1, x2, y2, z2, ...]
        """
        # Extract the data list from the message
        data = msg.data
        
        # Check if data has at least time (2 floats) + one point (3 floats)
        if len(data) < 5:
            return

        # Create a new Marker object
        marker = Marker()
        marker.header.frame_id = "fr3_link0" 
        
        # --- FIX IMPORTANTE: Usa il timestamp del messaggio Julia ---
        # I primi due valori sono secondi e nanosecondi
        sec = int(data[0])
        nanosec = int(data[1])
        
        # Imposta il tempo del marker identico a quello della simulazione
        marker.header.stamp.sec = sec
        marker.header.stamp.nanosec = nanosec
        
        marker.ns = "vmc_chain"
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.015 
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 1.0
        marker.color.a = 1.0

        # --- FIX IMPORTANTE: Il loop parte da 2, non da 0 ---
        # Saltiamo indice 0 e 1 perché sono il tempo
        for i in range(2, len(data), 3):
            # Ensure there is a full triplet available
            if i + 2 < len(data):
                p = Point()
                p.x = float(data[i])
                p.y = float(data[i+1])
                p.z = float(data[i+2])
                marker.points.append(p)

        self.marker_pub.publish(marker)

def main(args=None):
    # Initialize the ROS 2 client library
    rclpy.init(args=args)
    
    # Create an instance of the ChainVisualizer node
    node = ChainVisualizer()
    
    # Spin the node to keep it active and processing callbacks
    rclpy.spin(node)
