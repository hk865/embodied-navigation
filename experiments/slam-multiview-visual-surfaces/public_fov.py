"""保持 2A 判决不变，对照预测球的投影可见域和去除投影限制后的有限回波。"""

from dataclasses import replace
import numpy as np

from fragment_claims import claim_fragments


def compare_visibility(evidence, early, continuation, predictions, tracking):
    """仅放开对照片段查询域，不向跟踪器补种或反馈任何新观测。"""
    finite = np.all(np.isfinite(evidence.points_submap), axis=1)
    return claim_fragments(replace(evidence, in_range=finite), early, continuation, predictions, tracking)
