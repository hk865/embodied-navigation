"""校验已完成的四段对照，导出全部面元分层与相对 G 的射线增量。"""
from argparse import ArgumentParser
from pathlib import Path

from embodied_navigation.localization_mapping.ghost_texture.audit import audit_results

if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("joint", "geometry", "sensors", "images", "main", "cross", "audit"):
        p.add_argument(key, type=Path)
    print(audit_results(**vars(p.parse_args())))
