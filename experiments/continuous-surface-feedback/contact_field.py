"""在物理片内部按重心坐标累积实测近端、同束额外回波和仅见远端三类支持。"""

import numpy as np


class ContactField:
    """在物理面片内按重心坐标累积近端、远端和双回波证据。"""
    def __init__(self, mesh, graph):
        # 折边两侧可以共用顶点位置，不能共用材质票数。
        sheet = graph["sheet"][graph["tile"]]
        pair = sheet[:, None].astype(np.int64)*len(mesh.vertices)+mesh.faces
        _, groups = np.unique(pair.ravel(), return_inverse=True)
        self.corners = groups.reshape(mesh.faces.shape)
        self.count = np.zeros((int(groups.max())+1, 3))

    def add(self, face, weights, near, dual, beyond):
        """把同一批射线的三类支持按交点权重分到面片。"""
        # 双层命中是近端样本的子集。发生额外回波时前面仍有物理支撑。
        for col, mark in enumerate((near, dual, beyond)):
            row = self.corners[face[mark]]
            np.add.at(self.count[:, col], row.ravel(), weights[mark].ravel())

    def export(self, graph, hits, multiple):
        """结合面片邻接关系和回波计数导出接触证据。"""
        sheet = graph["sheet"]
        rate = np.bincount(sheet, multiple)/np.maximum(1., np.bincount(sheet, hits))
        return dict(corners=self.corners.astype(np.int32), support=self.count.astype(np.float32),
                    rate=rate[sheet].astype(np.float32))


def query(field, face, bary, tile, layers):
    """插值时先合并支持再取比例。无证据或单独出现的第二回波均不能否定近面。"""
    hit = face >= 0
    group = tile[face]
    values = field["support"][field["corners"][face]]
    near, extra, beyond = np.einsum("ij,ijk->ik", bary, values).T
    # 支持显著且整面重复命中时，局部应达到该面的半数响应。弱双回波面保留独立视差判据。
    strong = layers["paired"][group] & (field["rate"][group] >= .20)
    local = (near >= 5) & (extra >= .5*field["rate"][group]*near)
    normal = np.where(strong, local, layers["combined"][group])
    # 多次只有远端，近面可能来自融合时封闭的孔洞。这里只标未知，不能当成可通行。
    ambiguous = (beyond >= 5) & (beyond > near)
    return dict(resolved=hit & normal, contested=hit & ambiguous)
