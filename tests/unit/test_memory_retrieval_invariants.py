from __future__ import annotations

from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory import (
    label_match_score, label_strict_match,
)
from embodied_navigation.localization_mapping.semantic_mapping.tree_graph_retrieval._common import (
    _label_match_score,
)
from embodied_navigation.localization_mapping.semantic_mapping.tree_graph_retrieval.retriever import (
    TreeGraphRetriever,
)
from embodied_navigation.localization_mapping.semantic_mapping.tree_graph_retrieval.tree import TreeNode


class LexicalProperties(unittest.TestCase):
    def test_aliases_and_instruction_padding(self):
        aliases = [('boiler', 'water heater'), ('sofa', 'couch'), ('cushion', 'pillow'),
                   ('rug', 'carpet'), ('tv', 'television'), ('fridge', 'refrigerator'),
                   ('nightstand', 'bedside table'), ('armchair', 'chair'),
                   ('trash can', 'bin'), ('trash can', 'garbage'), ('sink', 'basin')]
        for (left, right), prefix in product(aliases, ('', 'find the ', 'please navigate to a ')):
            for query, label in ((left, right), (right, left)):
                with self.subTest(query=query, label=label, prefix=prefix):
                    self.assertEqual(label_match_score(prefix + query, label), 100.0)
                    self.assertEqual(_label_match_score(prefix + query, label), 1.0)
        self.assertGreater(_label_match_score('find the yellow cushion', 'cushion'), 0.0)
        self.assertGreater(_label_match_score('soft striped yellow cushion', 'round pillow'), 0.0)
        self.assertEqual(_label_match_score('board', 'cardboard'), 0.0)
        self.assertEqual(_label_match_score('find the', 'near the'), 0.0)
        self.assertFalse(label_strict_match('boiler', 'water heater'))


class RetrievalProperties(unittest.TestCase):
    def setUp(self):
        self.r = TreeGraphRetriever()
        self.r.reranker = SimpleNamespace(weights=np.ones(7))
        self.r._active_observations = Mock(return_value=({}, set()))
        self.r.graph = Mock(appearance_recompute_count=0, odometry_edge_recompute_count=0)
        self.r.graph._nodes = {}
        self.r.graph.outgoing_edges.return_value = ()
        self.r.graph.resolve_node_world_xyz_with_meta.side_effect = (
            lambda node, **kw: (node.xyz, node.resolve_snapshot(**kw), 0, 0))
        self.r.graph.diffuse.side_effect = self.diffuse
        self.r.voxel_index = Mock()
        self.r.voxel_index.query_radius.side_effect = self.neighbors
        self.r.voxel_index.distance_to_entity.side_effect = (
            lambda nid, xyz, **kw: np.linalg.norm(self.r.graph._nodes[nid].xyz - xyz))
        self.r.appearance_index = Mock(size=1, recompute_count=0)
        self.r.appearance_index.search.return_value = ()
        self.add_tree_node('kitchen', 'room', 'kitchen')
        self.add_tree_node('den', 'room', 'den')
        self.add_object('near', 'vase', '', 'kitchen', 0.0)
        self.add_object('far', 'seat', 'striped purple velvet', 'den', 9.0)

    def add_tree_node(self, nid, level, text, parent=None):
        tree = self.r.tree
        node = TreeNode(node_id=nid, level=level, label=text)
        tree._nodes[nid] = node
        tree._by_level[level].add(nid)
        tree._text_history[nid] = {'sensor': {(1, 0): set(text.split())}}
        if parent is not None:
            tree._nodes[parent].child_ids.add(nid)
            node.parent_ids.add(parent)
            tree._links[parent, nid] = {'sensor': {(1, 0): 1.0}}

    def add_object(self, nid, label, description, room, x):
        self.add_tree_node(nid, 'leaf', label, room)
        snap = SimpleNamespace(label=label, description=description, ts_ns=1, pose_revision=0,
                               observation_id=nid, submap_id='s', extent_xyz=None,
                               view_quality_score=0.0)
        self.r.graph._nodes[nid] = SimpleNamespace(node_kind='instance',
            resolve_snapshot=Mock(return_value=snap), xyz=np.array([x, 0.0, 0.0]))

    def neighbors(self, xyz, *, radius_m, allowed_entity_ids, **kw):
        hits = []
        for nid in allowed_entity_ids:
            distance = np.linalg.norm(self.r.graph._nodes[nid].xyz - xyz)
            if distance <= radius_m:
                hits.append((nid, distance, 1))
        return hits

    @staticmethod
    def diffuse(scores, **kw):
        return {nid: SimpleNamespace(score=score, path=(nid,), hop=0, via_edge_kinds=(),
                                     evidence_ns=kw['seed_evidence_ns'][nid],
                                     required_revision=kw['seed_required_revision'][nid])
                for nid, score in scores.items()}

    def test_description_reaches_retrieval_and_changes_results(self):
        text = 'find the striped purple velvet'
        self.assertEqual(self.r.retrieve('cushion').candidates, ())
        for category, description in [('cushion', text), (text, None), (None, text)]:
            with self.subTest(category=category, description=description):
                result = self.r.retrieve(category, description=description)
                self.assertEqual([c.entity_id for c in result.candidates], ['far'])
                self.assertIsNone(result.abstain_reason)

    def test_proximity_and_room_hints_cannot_create_a_target(self):
        for x, hint in product((0.0, 0.25, 4.5, 9.0), ('den', 'kitchen', 'unknown')):
            with self.subTest(x=x, hint=hint):
                result = self.r.retrieve('boiler', query_world_xyz=(x, 0, 0),
                                         region_hints=(hint,), emit_deltas=True)
                self.assertEqual(result.candidates, ())
                self.assertEqual(result.emitted_deltas, ())
                self.assertEqual(result.abstain_reason, 'no_semantic_match')
        spatial = self.r.retrieve(None, query_world_xyz=(0, 0, 0))
        self.assertEqual(spatial.candidates[0].entity_id, 'near')
        self.assertIsNone(spatial.abstain_reason)
        self.assertIsNone(self.r.retrieve('boiler', top_k=0).abstain_reason)

    def test_diffusion_cannot_turn_an_unrelated_neighbor_into_a_target(self):
        def with_neighbor(scores, **kw):
            hits = self.diffuse(scores, **kw)
            hits['near'] = SimpleNamespace(score=0.9, path=('far', 'near'), hop=1,
                                          via_edge_kinds=(), evidence_ns=1, required_revision=0)
            return hits
        self.r.graph.diffuse.side_effect = with_neighbor
        result = self.r.retrieve('seat', query_world_xyz=(0, 0, 0))
        self.assertEqual([c.entity_id for c in result.candidates], ['far'])

    def test_wrong_populated_room_preserves_lexical_description_and_visual_recall(self):
        entry = SimpleNamespace(entity_id='far', observation_id='far', produced_ns=1,
                                entity_learned_ns=1)
        self.r.appearance_index.search.return_value = [(entry, 0.9)]
        for query, vec in [('seat', None), ('striped velvet', None), (None, [1.0])]:
            with self.subTest(query=query, vec=vec):
                result = self.r.retrieve(query, query_visual_vec=vec, region_hints=('kitchen',),
                                         query_world_xyz=(0, 0, 0))
                self.assertFalse(result.fallback_triggered)
                self.assertEqual(result.matched_branch_ids, ('kitchen',))
                self.assertEqual(result.pruned_leaf_count, 2)
                self.assertEqual([c.entity_id for c in result.candidates], ['far'])
        fallback = self.r.retrieve('seat', region_hints=('attic',))
        self.assertTrue(fallback.fallback_triggered)
        self.assertEqual([c.entity_id for c in fallback.candidates], ['far'])

    def test_branch_support_breaks_ties_with_bounded_effect(self):
        self.add_object('other', 'seat', 'striped purple velvet', 'kitchen', 8.0)
        for hint, preferred in [('den', 'far'), ('kitchen', 'other')]:
            with self.subTest(hint=hint):
                result = self.r.retrieve('seat', region_hints=(hint,))
                self.assertEqual({c.entity_id for c in result.candidates}, {'other', 'far'})
                first, second = result.candidates
                self.assertEqual(first.entity_id, preferred)
                self.assertGreater(first.score, second.score)
                self.assertLessEqual(first.score - second.score, 0.15)


    def test_exact_label_tie_uses_room_hint_at_score_ceiling(self):
        self.add_object('a-lamp', 'lamp', '', 'kitchen', 3.0)
        self.add_object('z-lamp', 'lamp', '', 'den', 8.0)
        for hint, order in [('den', ['z-lamp', 'a-lamp']), ('kitchen', ['a-lamp', 'z-lamp'])]:
            with self.subTest(hint=hint):
                result = self.r.retrieve('lamp', region_hints=(hint,))
                self.assertEqual([c.entity_id for c in result.candidates], order)
                self.assertEqual([c.score for c in result.candidates], [1.0, 1.0])

    def _waypoint_daemon(self):
        from functools import partial
        from embodied_navigation.agent.adapters import habitat_daemon

        daemon_type, = (cls for cls in vars(habitat_daemon).values()
                        if isinstance(cls, type) and cls.__module__ == habitat_daemon.__name__
                        and 'set_active_target' in vars(cls) and 'current_candidates' in vars(cls))
        daemon = object.__new__(daemon_type)
        daemon._active_target = ''
        daemon._clear_disambiguation = Mock()
        daemon.memory_backend = 'tree_graph'
        daemon.tree_retriever = self.r
        daemon.stop_radius_m = 1.0
        daemon.total_tree_candidate_queries = 0
        daemon.pose_revision = 0
        daemon.agent_pose = Mock(return_value=((0.0, 0.0, 0.0), 0.0, None))
        daemon.occ_grid = Mock()
        daemon.occ_grid.extract_frontiers.return_value = []
        daemon.occ_grid.extract_stair_portals.return_value = []
        daemon._precise_approach_xy = Mock(return_value=None)
        daemon._target_text_embedding = Mock(return_value=None)
        daemon.memory = habitat_daemon.HierarchicalMemoryStore(
            habitat_daemon.KeyframeSceneGraph(), default_stop_radius_m=daemon.stop_radius_m)
        daemon.causal_ledger = habitat_daemon.CausalMemoryLedger()

        # 固定查询前缀，使用真实的检索、top_objects 转换和航点投影。
        daemon._causal_prefix_bounds = Mock(return_value=(1, 0))
        daemon._build_isolated_prefix_retriever = Mock(return_value=(self.r, daemon.causal_ledger))
        daemon._prefix_region_hints_and_coverage = Mock(return_value=((), []))
        daemon.query_world_memory = partial(daemon.query_world_memory, as_of_ns=1, pose_revision=0)
        return daemon

    def test_near_edge_keeps_vase_as_context_only(self):
        from embodied_navigation.agent.adapters import habitat_daemon

        daemon = self._waypoint_daemon()
        seat, vase = 'inst:seat', 'inst:vase'
        for nid, label, x in [(seat, 'seat', 3.0), (vase, 'vase', 4.0)]:
            self.add_object(nid, label, '', 'den', x)
            daemon.causal_ledger.record_observation(habitat_daemon.ImmutableObservation(nid, 1, '1', 's'))

        edge = SimpleNamespace(src_id=seat, dst_id=vase, edge_kind='near', weight=0.9)
        self.r.graph.outgoing_edges = lambda nid, **kw: (edge,) if nid == seat else ()

        def diffuse(scores, **kw):
            hits = self.diffuse(scores, **kw)
            self.assertIn(edge.src_id, scores)
            self.assertNotIn(edge.dst_id, scores)
            self.assertTrue(kw['edge_filter'](edge))
            hits[edge.dst_id] = SimpleNamespace(
                score=scores[edge.src_id] * edge.weight, path=(edge.src_id, edge.dst_id),
                hop=1, via_edge_kinds=(edge.edge_kind,), evidence_ns=1, required_revision=0)
            return hits

        self.r.graph.diffuse.side_effect = diffuse
        by_id = {c.entity_id: c for c in self.r.retrieve('seat').candidates}
        self.assertTrue(by_id[seat].semantic_matched)
        self.assertEqual((by_id[vase].hop, by_id[vase].via_edge_kinds), (1, ('near',)))
        self.assertFalse(by_id[vase].semantic_matched)
        rows = daemon.query_world_memory('seat')['top_objects']
        self.assertEqual([(r['object_id'], r['semantic_matched']) for r in rows], [('seat', True)])
        waypoints = daemon._tree_graph_goal_candidates('seat', (0.0, 0.0, 0.0))
        self.assertIn(('M1', 'seat'), [(w['id'], w['object_id']) for w in waypoints])
        self.assertNotIn('vase', [w['object_id'] for w in waypoints])

    def test_precise_waypoint_requires_verified_visual_or_description_evidence(self):
        from unittest.mock import patch
        from embodied_navigation.agent.adapters import habitat_daemon

        daemon = self._waypoint_daemon()
        daemon._precise_approach_xy.return_value = Mock()
        vase = dict(object_id='vase', label='vase', world_xyz=[4.0, 0.0, 0.0],
                    semantic_matched=False, visual_score=0.01)
        footrest = dict(object_id='footrest', label='footrest', world_xyz=[3.0, 0.0, 0.0],
                        semantic_matched=True)
        for field in ('description_score', 'visual_score'):
            with self.subTest(field=field):
                daemon.query_world_memory = Mock(return_value={'top_objects': [
                    vase, dict(footrest, **{field: 0.05})]})
                with patch.object(habitat_daemon, 'project_object_xy', return_value=((2.0, 0.0), 3.0)) as project:
                    rows = daemon._tree_graph_goal_candidates('cushion', (0.0, 0.0, 0.0))
                project.assert_called_once()
                self.assertEqual([(r['id'], r['object_id']) for r in rows], [('M1', 'footrest')])

    def test_active_description_reaches_current_memory_waypoints(self):
        from embodied_navigation.agent.adapters import habitat_daemon

        daemon = self._waypoint_daemon()
        self.add_object('inst:ottoman', 'footrest', 'woven indigo fabric', 'den', 3.0)
        daemon.causal_ledger.record_observation(
            habitat_daemon.ImmutableObservation('inst:ottoman', 1, '1', 's'))
        self.r.retrieve = Mock(wraps=self.r.retrieve)

        daemon.set_active_target('cushion', target_description='woven indigo fabric')
        candidates = daemon.current_candidates('cushion')
        self.assertEqual([row['object_id'] for row in candidates], ['ottoman'])
        self.assertEqual(self.r.retrieve.call_args.args, ('cushion',))
        self.assertEqual(self.r.retrieve.call_args.kwargs['description'], 'woven indigo fabric')
        daemon._target_text_embedding.assert_called_with('woven indigo fabric')

        daemon.set_active_target('cushion')
        self.assertEqual(daemon.current_candidates('cushion'), [])
        self.assertIsNone(self.r.retrieve.call_args.kwargs['description'])


if __name__ == '__main__':
    unittest.main()
