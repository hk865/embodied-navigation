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
            if path.parts[0] not in {"src", "scripts", "configs", "docs"}:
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
