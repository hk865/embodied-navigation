"""在显式指定的空闲 ROS 域验证实际订阅端点。无需启动仿真、控制器或消息发布端。"""

import os
from unittest import TestCase

from embodied_navigation.perception.street_observer import TOPICS, sensor_node


class StreetObserverRosTests(TestCase):
    def test_subscription_whitelist_no_ros_publishers_or_services(self):
        from rclpy.executors import SingleThreadedExecutor
        from sensor_msgs.msg import Image

        domain = int(os.environ["ROS_DOMAIN_ID"])
        with sensor_node(domain, lambda *_: self.fail("测试域应当空闲")) as node:
            self.assertEqual(node.context.get_domain_id(), domain)
            self.assertEqual(sorted(s.topic_name for s in node.subscriptions), sorted(TOPICS))
            self.assertEqual(list(node.publishers), [])
            self.assertEqual(list(node.services), [])
            self.assertEqual(list(node.clients), [])
            self.assertFalse(node.get_parameter("use_sim_time").value)
            self.assertFalse(node.get_parameter("start_type_description_service").value)
            with self.assertRaises(RuntimeError):
                node.create_subscription(Image, "/other", lambda _: None, 1)
            with self.assertRaises(RuntimeError):
                node.create_publisher(Image, "/other", 1)
            with SingleThreadedExecutor(context=node.context) as executor:
                executor.add_node(node)
                executor.spin_once(timeout_sec=0.01)
                self.assertEqual(list(node.publishers), [])
