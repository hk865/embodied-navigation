"""用 Jazzy 实测发现顺序核对 GID 先到、节点名后到和重启。"""

from types import SimpleNamespace
import unittest

from embodied_navigation.perception.street_observer import LIO_ODOMETRY, PublisherGuard, RGB, TOPICS


class DiscoveryNames(unittest.TestCase):
    def setUp(self):
        self.active = {t: [SimpleNamespace(node_namespace="/", node_name="camera" if t == RGB else "lio",
                                          endpoint_gid=bytes([i+1])*16)] for i, t in enumerate(TOPICS)}
        self.node = SimpleNamespace(get_publishers_info_by_topic=self.active.get)
        self.guard = PublisherGuard()

    def test_unresolved_name_is_not_a_restart_or_a_ready_pair(self):
        for key, temporary in (("node_name", "_NODE_NAME_UNKNOWN_"),
                               ("node_namespace", "_NODE_NAMESPACE_UNKNOWN_")):
            for topic in TOPICS:
                with self.subTest(topic=topic, field=key):
                    endpoint = self.active[topic][0]
                    old = getattr(endpoint, key)
                    setattr(endpoint, key, temporary)
                    self.assertFalse(self.guard.check(self.node))
                    setattr(endpoint, key, old)
                    self.assertTrue(self.guard.check(self.node))

    def test_gid_change_is_rejected_even_before_first_name_resolution(self):
        endpoint = self.active[RGB][0]
        endpoint.node_name = "_NODE_NAME_UNKNOWN_"
        self.assertFalse(self.guard.check(self.node))
        endpoint.node_name = "camera"
        endpoint.endpoint_gid = b"x"*16
        with self.assertRaises(RuntimeError):
            self.guard.check(self.node)

    def test_temporarily_unresolved_name_does_not_erase_known_identity(self):
        self.assertTrue(self.guard.check(self.node))
        endpoint = self.active[LIO_ODOMETRY][0]
        endpoint.node_namespace = "_NODE_NAMESPACE_UNKNOWN_"
        self.assertFalse(self.guard.check(self.node))
        endpoint.node_namespace = "/other"
        with self.assertRaises(RuntimeError):
            self.guard.check(self.node)
