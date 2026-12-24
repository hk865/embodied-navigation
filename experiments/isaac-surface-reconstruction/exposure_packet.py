"""同曝光渲染数据的获取与存储，区分停稳读取和连续帧写入回调。"""

import numpy as np

from embodied_navigation.common.runtime_io import sha256_file


def camera_time(clock, reading):
    """用当前渲染产品的时钟核对相机时间。播放时间在本场景中可能恒为零。"""
    from isaacsim.core.simulation_manager import _simulation_manager
    from embodied_navigation.simulation.dynanav.capture.sensors import _reference_pair

    pair = _reference_pair([clock["fabricFrameTimeNumerator"], clock["fabricFrameTimeDenominator"]])
    iface = _simulation_manager.acquire_simulation_manager_interface()
    stamp = iface.get_simulation_time_at_time(pair)
    return dict(reference=list(pair), camera_ns=round(stamp*1e9), camera_aux_ns=round(reading*1e9))


def render_clock(annotations):
    """从同一次曝光的渲染标注中读取采样时钟。"""
    return camera_time(annotations["rpFabricTime"].get_data(),
                       annotations["IsaacReadSimulationTime"].get_data()["simulationTime"])


def sample_arrays(annotations):
    """停稳采集时校验读取前后指向同一次曝光。"""
    clock = render_clock(annotations)
    rgb = annotations["rgb"].get_data()
    depth = annotations["distance_to_image_plane"].get_data()
    mask = annotations["instance_id_segmentation"].get_data()
    if clock != render_clock(annotations):
        raise RuntimeError("读取相机各产品期间时间戳改变")
    return rgb, depth, mask, clock


def camera_events(product, ann):
    """在同一个渲染产品的写入回调中保存像素、内外参与时钟，按曝光关联整圈雷达。"""
    from collections import deque
    import omni.replicator.core as rep
    from embodied_navigation.simulation.dynanav.capture.sensors import _owned_camera_value

    class Exposures(rep.Writer):
        def __init__(self):
            self.data_structure = "renderProduct"
            self.annotators = list(ann.values())
            self.cache = deque(maxlen=14)
            self.failure = None

        def write(self, data):
            try:
                for record in data["renderProducts"].values():
                    aux = record["IsaacReadSimulationTime"]["simulationTime"]
                    clock = camera_time(record["rpFabricTime"], aux)
                    params = record["CameraParams"]
                    view = np.linalg.inv(np.asarray(params["cameraViewTransform"]).reshape(4, 4))
                    mask = record["instance_id_segmentation"]
                    # 原生写入回调把实例索引表展开到产品内。停稳读取由标注器包装在 info 中。
                    sample = (record["rgb"]["data"], record["distance_to_image_plane"]["data"],
                              dict(data=mask["data"], info=dict(idToLabels=mask["idToLabels"])), clock)
                    self.cache.append(_owned_camera_value((clock["camera_ns"], view, params, sample)))
            except Exception as error:
                self.failure = error

        def get(self, stamp):
            if self.failure:
                raise self.failure
            for record in self.cache:
                if abs(record[0]-stamp) <= 1:
                    return record
            raise ValueError(f"曝光缺失，期望 {stamp}，事件时间 {[r[0] for r in self.cache]}")

    sink = Exposures()
    sink.attach([product])
    return sink


def save_sample(arrays, scan, out, key, names):
    """独立保存评分用的实例编号。推断程序只接收彩色、测距和标定。"""
    from PIL import Image

    rgb, values, mask, clock = arrays
    color = np.ascontiguousarray(rgb[:, :, :3])
    depth = np.ascontiguousarray(values).squeeze()
    layer = mask["data"].squeeze()
    identities = mask["info"]["idToLabels"]
    ids = np.unique(layer)
    mapping = {}
    for idx in ids:
        path = str(identities.get(str(idx), identities.get(int(idx), "")))
        if path not in names:
            names[path] = len(names) + 1
        mapping[int(idx)] = names[path]
    lut = np.array([mapping[int(idx)] for idx in ids], np.uint16)
    inst = lut[np.searchsorted(ids, layer)]
    if color.shape[:2] != depth.shape or inst.shape != depth.shape:
        raise ValueError("不同渲染产品分辨率不一致")
    finite = np.isfinite(depth) & (depth > 0) & (depth < 65)
    z = np.zeros(depth.shape, dtype=np.uint16)
    z[finite] = np.rint(depth[finite] * 1000).astype(np.uint16)
    subset = np.isfinite(scan["xyz"]).all(1) & ((scan["flags"] & 64) != 0)
    subset &= np.linalg.norm(scan["xyz"], axis=1) > 0.3
    paths = [out / sub / (key + ext) for sub, ext in (
        ("rgb", ".png"), ("depth", ".png"), ("instances", ".png"), ("laser", ".npz"))]
    for a, path in zip((color, z, inst), paths[:3]):
        Image.fromarray(a).save(path, compress_level=2)
    np.savez_compressed(paths[3], raw_index=np.flatnonzero(subset).astype(np.uint32),
                        **{k: scan[k][subset] for k in ("xyz", "offset", "channel")})
    return dict(**clock, files={str(p.relative_to(out)): sha256_file(p) for p in paths},
                hits=int(subset.sum()), depth=int(finite.sum()), mean_rgb=float(color.mean()))
