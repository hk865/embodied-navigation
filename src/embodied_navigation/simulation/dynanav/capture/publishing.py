"""在冻结配置边界解析发布选项。只有缺少对应字段的旧入口才读取原有进程约定。"""

import os


def _option(experiment, key, legacy):
    if key not in experiment:
        return os.environ.get(legacy) == "1"
    value = experiment[key]
    if type(value) is not bool:
        raise ValueError(f"{key} 必须为布尔值")
    return value


def reliable_source_writers(experiment):
    """解析传感器写端可靠性，显式布尔值优先于旧录包配置。"""
    return _option(experiment, "reliable_source_writers", "DYNANAV_RECORD_RELIABLE")


def publishing_options(experiment):
    """将传感器、消息封装和追踪日志的选择固定到一份可序列化配置中。"""
    return {
        "reliable_source_writers": reliable_source_writers(experiment),
        "rtx_complete_scan": _option(experiment, "rtx_complete_scan", "DYNANAV_RTX_COMPLETE_SCAN"),
        "publish_trace": _option(experiment, "publish_trace", "DYNANAV_PUBLISH_TRACE"),
    }
