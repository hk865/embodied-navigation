"""检查项目源码依赖、脚本规模和仓库路径的实际水位。"""

import ast
from collections import Counter
from importlib.util import resolve_name
from pathlib import Path
import re
import subprocess
import unittest

from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


ROOT = Path(__file__).resolve().parents[2]
LONG_SCRIPTS = {
    "scripts/run_dynanav_lio.sh": 684,
    "scripts/run_dynanav_native_exploration.sh": 648,
}
LOCAL_PATH = re.compile(
    rb"(?:/(?:home|media|Users|Volumes)/[\w-]+(?=/|\b)|/mnt/[a-zA-Z]/|(?<![\w])[a-zA-Z]:[\\/])"
)


def module_name(path):
    parts = path.with_suffix("").parts
    if parts[0] in {"src", "scripts"}:
        parts = parts[1:]
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def dependencies(node, package):
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    base = resolve_name("." * node.level + (node.module or ""), package) if node.level else node.module
    return [f"{base}.{alias.name}" for alias in node.names]


class ArchitectureGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 同时检查已跟踪源码与本次拟纳入版本管理的新文件。
        output = subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT
        )
        cls.files = [Path(name) for name in output.decode().split("\0") if name and (ROOT / name).is_file()]

    def test_machine_paths(self):
        violations = []
        for path in self.files:
            if path.parts[0] not in {"src", "scripts", "configs", "docs", ".agents", "experiments", "README.md"}:
                continue
            content = (ROOT / path).read_bytes()
            if b"\0" not in content and (match := LOCAL_PATH.search(content)):
                line = content.count(b"\n", 0, match.start()) + 1
                violations.append(f"{path}:{line}")
        self.assertEqual(violations, [])

    def test_python_file_sizes(self):
        self.assertEqual([
            str(path) for path in self.files if path.suffix == ".py"
            and (ROOT / path).stat().st_size > 105_000
        ], [])

    def test_cpp_file_sizes(self):
        """C++ 源文件体积门禁：常规上限 105,000 B，拆分目录上限 95,000 B，模块化拆分件上限 900 行 / 90,000 B。"""
        suffixes = {".cpp", ".cc", ".h", ".hpp"}
        # 这两个目录承担阶段化拆分，单文件必须更薄，避免再次长成巨型翻译单元。
        split_roots = (
            "src/embodied_navigation/localization_mapping/unified_map_core",
            "src/embodied_navigation/localization_mapping/live_frontend",
        )
        # 模块化拆分件的明确范围：unified_map_core 的全部头文件与实现，
        # 加 live_frontend_core 由原巨型文件拆出的 LIVMapper / vio / voxel / lio 翻译单元，
        # 连同这些模块对外暴露的头文件（LIVMapper.h / vio.h / voxel_map.h）与
        # 只声明契约的 surface_pipeline_hook.hpp、plane_retirement.hpp，
        # 以及统一表面观测挂钩与持久可视化点文件。
        core_root = "src/embodied_navigation/localization_mapping/live_frontend/live_frontend_core/"
        split_unit_pattern = re.compile(
            r"^(?:LIVMapper\.(?:h|cpp)|vio\.h|voxel_map\.h|"
            r"(?:liv|vio|voxel)_.*\.(?:h|hpp|cpp)|"
            r"lio_iekf\.cpp|surface_pipeline_hook\.hpp|plane_retirement\.hpp|"
            r"unified_free_ray_validation\.hpp|unified_observation_hook_finalize\.cpp|"
            r"test_unified_observation_hook(?:_support)?\.(?:hpp|cpp)|"
            r"unified_observation_hook\.(?:h|hpp|cpp)|visual_point\.(?:h|cpp))$"
        )
        global_oversize, split_oversize, split_unit_oversize = [], [], []
        for path in self.files:
            if path.suffix not in suffixes or path.parts[0] == "third_party":
                continue
            name = path.as_posix()
            size = (ROOT / path).stat().st_size
            if size > 105_000:
                global_oversize.append(f"{name}:{size}")
            if name.startswith(split_roots) and size > 95_000:
                split_oversize.append(f"{name}:{size}")
            # 拆分件同时卡字节与行数：只卡字节会放过“行数翻倍但续行少”的巨型单元。
            in_split_units = name.startswith(f"{split_roots[0]}/") or (
                name.startswith(core_root) and split_unit_pattern.match(path.name)
            )
            if not in_split_units:
                continue
            lines = len((ROOT / path).read_bytes().splitlines())
            if size > 90_000 or lines > 900:
                split_unit_oversize.append(f"{name}:{size}B/{lines}L")
        self.assertEqual(global_oversize, [])
        self.assertEqual(split_oversize, [])
        self.assertEqual(split_unit_oversize, [])

    def test_backend_orchestration_size(self):
        backend = ROOT / "src/embodied_navigation/localization_mapping/backend/backend.py"
        self.assertLess(len(backend.read_bytes().splitlines()), 600)

    def test_script_lengths(self):
        self.assertTrue(all(name.endswith(".sh") for name in LONG_SCRIPTS))
        oversize = [
            path.as_posix() for path in self.files if path.parts[0] == "scripts"
            and path.suffix.lower() != ".md"
            and len((ROOT / path).read_bytes().splitlines()) > LONG_SCRIPTS.get(path.as_posix(), 290)
        ]
        self.assertEqual(oversize, [])

    def test_unified_map_core_zero_ros_dependencies(self):
        """unified_map_core 只允许依赖 C++17 与 Eigen3：头文件与 CMake 构建脚本都禁止 ROS/PCL/OpenCV 依赖。"""
        # 头文件按目录前缀判定；裸名 "pcl" 之类不作为前缀，避免误伤无关文件名。
        forbidden_headers = (
            "rclcpp/", "ros/", "sensor_msgs/", "geometry_msgs/", "nav_msgs/",
            "visualization_msgs/", "tf2", "pcl/", "opencv2/", "cv_bridge/",
        )
        # 构建脚本按 find_package / ament_* / target_link_libraries 里的完整包名判定。
        forbidden_packages = {
            "rclcpp", "sensor_msgs", "geometry_msgs", "nav_msgs", "visualization_msgs",
            "cv_bridge", "pcl", "opencv", "ament_cmake",
        }
        include = re.compile(rb'^[ \t]*#[ \t]*include[ \t]*[<"]([^">]+)[">]', re.MULTILINE)
        build_call = re.compile(
            r"\b(?:find_package|ament_target_dependencies|ament_export_dependencies|"
            r"target_link_libraries)\s*\(([^)]*)\)"
        )
        root = ROOT / "src/embodied_navigation/localization_mapping/unified_map_core"
        violations = []
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            for header in include.findall(path.read_bytes()):
                name = header.decode(errors="ignore").strip()
                if name.startswith(forbidden_headers):
                    violations.append(f"{path.relative_to(ROOT)}: {name}")
        cmake = root / "CMakeLists.txt"
        # CMake 注释里的说明文字不算依赖声明，逐行剔除行首注释后再匹配调用。
        script = "\n".join(
            line for line in cmake.read_text(encoding="utf-8").splitlines()
            if not line.lstrip().startswith("#")
        )
        # 独立构建的能力必须真的存在：Eigen3 是唯一允许的外部依赖。
        self.assertIn("find_package(Eigen3", script)
        for arguments in build_call.findall(script):
            for token in re.split(r"[^0-9A-Za-z_]+", arguments):
                if token.lower() in forbidden_packages:
                    violations.append(f"{cmake.relative_to(ROOT)}: {token}")
        self.assertEqual(violations, [])

    def test_module_cycles_and_private_dependencies(self):
        paths = [p for p in self.files if p.suffix == ".py" and p.parts[0] != "third_party"]
        modules = {module_name(p): p for p in paths if p.parts[0] in {"src", "scripts"}}
        indices = {name: index for index, name in enumerate(modules)}
        rows, columns = [], []
        private_imports = private_patches = protocols = 0
        for path in paths:
            name = module_name(path)
            package = name if path.stem == "__init__" else name.rpartition(".")[0]
            for node in ast.walk(ast.parse((ROOT / path).read_bytes(), filename=str(path))):
                if isinstance(node, ast.ClassDef) and path.parts[0] == "src":
                    for base in node.bases:
                        parent = base.value if isinstance(base, ast.Subscript) else base
                        if getattr(parent, "id", getattr(parent, "attr", None)) == "Protocol":
                            protocols += 1
                            break
                if isinstance(node, (ast.ImportFrom, ast.Import)):
                    if isinstance(node, ast.ImportFrom):
                        private_imports += sum(alias.name.startswith("_") for alias in node.names)
                    if modules.get(name) == path:
                        for target in dependencies(node, package):
                            if target.startswith("scripts."):
                                target = target.removeprefix("scripts.")
                            if target not in modules and isinstance(node, ast.ImportFrom):
                                target = target.rpartition(".")[0]
                            if target in indices:
                                rows.append(indices[name])
                                columns.append(indices[target])
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "object":
                    owner = node.func.value
                    if getattr(owner, "attr", None) == "patch" or getattr(owner, "id", None) == "patch":
                        attribute = node.args[1] if len(node.args) > 1 else next(
                            (kw.value for kw in node.keywords if kw.arg == "attribute"), None
                        )
                        if isinstance(attribute, ast.Constant) and isinstance(attribute.value, str):
                            private_patches += attribute.value.startswith("_")

        size = len(indices)
        graph = coo_matrix(([1] * len(rows), (rows, columns)), shape=(size, size)).tocsr()
        _, labels = connected_components(graph, directed=True, connection="strong")
        self.assertEqual([name for name, i in indices.items() if graph[i, i]], [])
        component_sizes = Counter(labels)
        cycles = sorted(
            [name for name, index in indices.items() if labels[index] == label]
            for label, count in component_sizes.items() if count > 1
        )
        self.assertEqual(cycles, [], "生产模块与脚本之间存在循环依赖")
        self.assertGreaterEqual(protocols, 12)
        self.assertLessEqual(private_imports, 160, "跨文件私有导入数量增加")
        self.assertLessEqual(private_patches, 20, "针对私有属性的补丁数量增加")
