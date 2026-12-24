"""有界局部联合优化。位姿与同一面片的法向偏置共享一次先验，不改历史图与原生状态。"""

from dataclasses import dataclass
import numpy as np

from embodied_navigation.common.geometry.rigid import inverse_transform
from embodied_navigation.localization_mapping.backend.pose_graph import PoseGraph
from embodied_navigation.simulation.dynanav.capture.lidar import COMPLETE_SCAN_PERIOD_NS
from observable_map import Constraint, ORDER


@dataclass(frozen=True)
class Node:
    """局部窗口内单帧的位姿与面片共享约束。"""
    revision: str
    stamp_ns: int
    native: np.ndarray
    linearization: np.ndarray
    term: Constraint


def edge_terms(nodes, continuous=False):
    """沿用位姿图右扰动与里程计相对边，在映射到保护器时换为旋转在前。"""
    graph = PoseGraph()
    graph.add_node("anchor", nodes[0].linearization)
    for i, node in enumerate(nodes):
        graph.add_node(i, node.linearization)
    consecutive = []
    for i, node in enumerate(nodes):
        if i == 0:
            graph.add_edge("anchor", 0, np.eye(4), np.diag(1/np.square([.025]*3+[.012]*3)))
        else:
            previous = nodes[i-1]
            elapsed = node.stamp_ns-previous.stamp_ns
            periods = elapsed/COMPLETE_SCAN_PERIOD_NS
            shift = inverse_transform(previous.native) @ node.native
            # 相邻位姿同源，只将相对运动当有界平滑项，绝不回写其后验协方差。
            weight = np.diag(1./np.square([.0018]*3+[.0008]*3))/periods
            if continuous and abs(elapsed-COMPLETE_SCAN_PERIOD_NS) <= 2:
                # 当前优化量为扫描末的位姿增量和扫内每周期斜率。前一时刻的增量是末增量减去斜率。
                # 这个虚节点只用于取图中雅可比，随即线性消去，不能再重复加入一条普通里程计边。
                key = ("start", i)
                graph.add_node(key, node.linearization)
                graph.add_edge(i-1, key, shift, weight)
                consecutive.append(i)
            else:
                graph.add_edge(i-1, i, shift, weight)
    h, g = graph.linearize()
    count = len(nodes)+len(consecutive)
    order = (np.arange(count)[:, None]*6+ORDER).ravel()
    h, g = h.toarray()[np.ix_(order, order)], g[order]
    dim = len(nodes[0].term.g)
    if dim == 6:
        return h, g
    rows = (np.arange(len(nodes))[:, None]*dim+np.arange(6)).ravel()
    lift = np.zeros((len(h), dim*len(nodes)))
    lift[np.arange(len(rows)), rows] = 1.
    for j, i in enumerate(consecutive, len(nodes)):
        block = lift[j*6:(j+1)*6, i*dim:(i+1)*dim]
        block[:, :6], block[:, 6:] = np.eye(6), -np.eye(6)
    return lift.T @ h @ lift, lift.T @ g


def joint_blocks(nodes, continuous=False):
    """同一局部面片在多帧中只占一个未知量。不同版本间不复用整型面号。"""
    if len({n.revision for n in nodes}) != 1:
        raise ValueError("不能把不同地图版本的同号面片当成同一地标")
    if any(a.stamp_ns >= b.stamp_ns for a, b in zip(nodes, nodes[1:])):
        raise ValueError("同一测量不能二次加入局部窗，窗口时间必须递增")
    h, g = edge_terms(nodes, continuous)
    dim = len(nodes[0].term.g)
    ids = np.unique(np.concatenate([node.term.ids for node in nodes]))
    b = np.zeros((len(h), len(ids)))
    diag = np.zeros(len(ids))
    prior = diag.copy()
    bias = diag.copy()
    seen = np.zeros(len(ids), int)
    for i, node in enumerate(nodes):
        part = slice(dim*i, dim*(i+1))
        c = node.term
        h[part, part] += c.H
        g[part] += c.g
        j = np.searchsorted(ids, c.ids)
        b[part, j] = c.cross
        diag[j] += c.diagonal
        bias[j] += c.bias
        prior[j] = c.prior
        seen[j] += 1
    return h, g, b, diag+prior, bias, int(np.sum(seen >= 2))


def solve(nodes, continuous=False, fixed=False):
    """消去所有面偏置后在小型稠密系统上解位姿。只返回当前增量与地图偏置诊断。"""
    h, g, b, diagonal, bias, shared = joint_blocks(nodes, continuous)
    if fixed:
        return -np.linalg.solve(h, g)[-len(nodes[-1].term.g):], shared, 0.
    scaled = b/diagonal
    delta = np.linalg.solve(h-scaled @ b.T, scaled @ bias-g)
    offsets = -(bias+b.T @ delta)/diagonal
    return delta[-len(nodes[-1].term.g):], shared, float(np.sqrt(np.mean(offsets**2))) if len(offsets) else 0.


def recent(history, node, maximum=5, adjacent=False):
    """保持不同位置或不同朝向的近邻，不用静止期间的相同视图填满窗口。"""
    result = [node]
    for other in reversed(history):
        if len(result) >= maximum or node.stamp_ns-other.stamp_ns > 1_500_000_000:
            break
        relative = inverse_transform(other.native) @ result[-1].native
        rotation = 3.-np.trace(relative[:3, :3])
        shift = np.linalg.norm(relative[:3, 3])
        direct = adjacent and abs(node.stamp_ns-other.stamp_ns-COMPLETE_SCAN_PERIOD_NS) <= 2
        if direct or shift >= .045 or rotation >= .04**2 or result[-1].stamp_ns-other.stamp_ns >= 400_000_000:
            result.append(other)
    return result[::-1]
