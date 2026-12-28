"""用内存中的发现快照验证三路同时存在，不依赖 ROS 运行时。"""

from types import SimpleNamespace
import unittest

from embodied_navigation.perception.street_observer import PublisherGuard, TOPICS, RGB


class CurrentPublishers(unittest.TestCase):
    def setUp(self):
        self.endpoints = {t: [SimpleNamespace(node_namespace="/dynanav", node_name="rgb" if t == RGB else "lio",
                                            endpoint_gid=[i+1])] for i, t in enumerate(TOPICS)}
        self.node = SimpleNamespace(get_publishers_info_by_topic=self.endpoints.get)
        self.guard = PublisherGuard()

    def test_missing_publisher_defers_render_and_same_source_can_return(self):
        self.assertTrue(self.guard.check(self.node))
        for topic in TOPICS:
            original = self.endpoints[topic]
            self.endpoints[topic] = []
            with self.subTest(topic=topic):
                self.assertFalse(self.guard.check(self.node))
                self.endpoints[topic] = original
                self.assertTrue(self.guard.check(self.node))
        self.endpoints.update({t: [] for t in TOPICS})
        self.assertFalse(self.guard.check(self.node))

    def test_absence_cannot_reset_the_history_or_hide_another_conflict(self):
        self.assertTrue(self.guard.check(self.node))
        self.endpoints[RGB] = []
        self.assertFalse(self.guard.check(self.node))
        other = next(t for t in TOPICS if t != RGB)
        self.endpoints[other][0].endpoint_gid = [255]
        with self.assertRaises(RuntimeError):
            self.guard.check(self.node)
