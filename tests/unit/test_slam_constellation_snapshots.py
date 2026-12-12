"""固定前缀的房间星座在建图及先验地图上只提供粗初猜。"""

import unittest
from types import SimpleNamespace as Record
from unittest.mock import Mock, patch
from types import ModuleType

import numpy as np

from embodied_navigation.localization_mapping.backend.config import BackendConfig
from embodied_navigation.localization_mapping.backend.keyframes import Keyframe
from embodied_navigation.localization_mapping.backend.loop_proposer import LoopProposer
from embodied_navigation.localization_mapping.backend.map_core_bridge import MapCoreBridge
from embodied_navigation.localization_mapping.backend.map_store import MapStore
from embodied_navigation.localization_mapping.backend.registration import IcpResult
from embodied_navigation.localization_mapping.backend.scan_context import descriptor
from embodied_navigation.localization_mapping.backend.session import MappingSession
from embodied_navigation.localization_mapping.backend.static_landmarks import StaticLandmarkMap
from embodied_navigation.localization_mapping.backend.verifier import LoopVerifierGate


def scene():
    key = Record(map_id="map", session_id="prior", epoch=1, end_offset=7,
                 as_of_ns=13, pose_revision=5, config_digest="frozen")
    query, anchors, objects = [], [], []
    translation = np.array([2., 1., .35])
    for i, center in enumerate(([1., -1., 0.], [5., 1., 1.], [-4., 4., .2], [3., 5., 1.1])):
        origin = np.array(center)
        extent = (.5, .7, .9)
        query.append(Record(centroid_body=origin, extent_xyz=extent, persistence=1.))
        ref = Record(event_id=f"event:{i}", capture_id=f"capture:{i}", learned_ns=3)
        objects.append(Record(state="verified", map_role="permanent", evidence=(ref,)))
        anchors.append(Record(anchor_id=f"object:{i}", source_kind="permanent", center_W=origin+translation,
                              dimensions_m=extent, valid_from_ns=3, valid_until_ns=None,
                              evidence_refs=(ref.event_id,)))
    snapshot = Record(key=key, surfaces=(), objects=objects)
    room = Record(room_id="room", snapshot_key=key, anchors=anchors)
    return snapshot, room, query, translation


class SnapshotConstellationTests(unittest.TestCase):
    def test_runtime_uses_installed_layout_provider(self):
        snapshot, room, _, _ = scene()
        name = "embodied_navigation.localization_mapping.semantic_mapping.layout"
        provider = ModuleType(name)
        provider.layout = Mock(return_value=Record(snapshot_key=snapshot.key, rooms=[room],
                                                  anchor_constellation=lambda room_id: room))
        with patch.dict("sys.modules", {name: provider}):
            bridge = MapCoreBridge.with_available_layout(Mock(), Mock())
            self.assertEqual(bridge.constellations(snapshot), (room,))
            provider.layout.assert_called_once_with(snapshot)

    def test_excludes_own_stale_unverified_and_movable_anchors(self):
        snap, room, obs, translation = scene()
        landmarks = StaticLandmarkMap()

        def retrieve():
            return landmarks.query_snapshot_constellations(obs, [room], snap, {0: np.eye(4)},
                         excluded_capture_ids={"now"}, stamp_ns=14, exclude=lambda k: False, max_candidates=3)

        found = retrieve()
        self.assertEqual(len(found), 1)
        np.testing.assert_allclose(found[0].T_target_query[:3, 3], translation, atol=1e-12)
        snap.objects[0].evidence[0].capture_id = "now"
        self.assertEqual(retrieve()[0].inliers, 3)
        for change, value, old in (("source_kind", "semi_static_aux", "permanent"),
                                   ("valid_until_ns", 10, None)):
            setattr(room.anchors[1], change, value)
            self.assertEqual(retrieve(), [])
            setattr(room.anchors[1], change, old)
        snap.objects[1].state = "tentative"
        self.assertEqual(retrieve(), [])
        room.snapshot_key = Record(**dict(vars(snap.key), end_offset=8))
        with self.assertRaises(ValueError):
            retrieve()

    def test_both_paths_retry_a_different_seed_and_require_fine_verification(self):
        for prior_mode in (False, True):
            with self.subTest(prior=prior_mode):
                snapshot, room, observations, translation = scene()
                config = BackendConfig(static_landmark_loop_enabled=True)
                cloud = np.array([o.centroid_body for o in observations])
                target = Keyframe((0, 3), 2, np.eye(4), np.eye(4), cloud, capture_ids=("history",))
                query = Keyframe((0, 3) if prior_mode else (1, 2), 20, np.eye(4), np.eye(4),
                                 cloud, capture_ids=("new",))
                desc = descriptor(cloud, config.scan_context)
                prior = MapStore() if prior_mode else None
                if prior is not None:
                    prior.add(target, np.eye(4), desc)
                bridge = Mock()
                bridge.constellations.return_value = (room,)
                session = MappingSession(config, prior, map_bridge=bridge)
                session.scan_snapshot = snapshot
                session.current_static_obs = observations
                store = prior if prior_mode else session.map
                if not prior_mode:
                    store.add(target, np.eye(4), desc)
                session.index.query = Mock(return_value=[(target.key, .01, 0.)])
                verifier = LoopVerifierGate(session)
                starts = []

                def register(source, target, initial, **kwargs):
                    starts.append(initial.copy())
                    if np.linalg.norm(initial[:3, 3] - translation) > .01:
                        return None
                    return IcpResult(initial, 1., .01, True)

                verifier.register = register
                proposer = LoopProposer(session, verifier)
                fetch = lambda k, exclude_keys: cloud
                orig = store.poses[target.key].copy()
                hit = proposer.search(store, query, desc, None, fetch)
                self.assertEqual(len(starts), 2)
                self.assertTrue(session.last_match_constellation)
                np.testing.assert_allclose(hit[1].T_target_source[:3, 3], translation, atol=1e-12)
                np.testing.assert_array_equal(store.poses[target.key], orig)
                bridge.constellations.assert_called_once_with(snapshot)
                verifier.register = Mock(return_value=None)
                self.assertIsNone(proposer.search(store, query, desc, None, fetch))
