import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge
import cv2


class ObjectFollower(Node):
    def __init__(self):
        super().__init__('object_follower')

        self.bridge = CvBridge()
        self.publisher = self.create_publisher(Twist, '/cmd_vel', 10)

        self.subscription = self.create_subscription(
            Image, '/camera/image', self.image_callback, 10
        )

        self.get_logger().info('Object Follower Started!')

    def stop_robot(self):
        self.publisher.publish(Twist())

    def image_callback(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        lower = (0, 100, 100)
        upper = (10, 255, 255)
        mask = cv2.inRange(hsv, lower, upper)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        cmd = Twist()

        if contours:
            largest = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest)

            if area > 500:
                x, y, w, h = cv2.boundingRect(largest)
                center_x = x + w // 2
                image_center = frame.shape[1] // 2
                error = center_x - image_center

                cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

                if area > 55000:
                    self.get_logger().info('Target close - STOP')
                else:
                    cmd.linear.x = 0.08
                    cmd.angular.z = max(-0.5, min(0.5, -0.002 * error))
                    self.get_logger().info('Following red object')

            else:
                self.get_logger().info('No target - STOP')
        else:
            self.get_logger().info('No target - STOP')

        self.publisher.publish(cmd)
        cv2.imshow('Object Follower Camera', frame)
        cv2.waitKey(1)


def main():
    rclpy.init()
    node = ObjectFollower()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_robot()
        node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
