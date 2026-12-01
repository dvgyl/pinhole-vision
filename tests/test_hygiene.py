"""The library does no IO, holds no mutable module state and names no machine-specific paths."""
import ast, unittest
from pathlib import Path

LIB = Path(__file__).resolve().parents[1] / "pinhole_vision"
IO_NAMES = {"open", "json", "pathlib", "Path", "os", "pickle", "shutil", "tempfile"}
IO_ATTRS = {"load", "save", "savez", "savetxt", "loadtxt", "fromfile", "tofile", "read_text", "write_text"}
MUTABLE = (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)


class Hygiene(unittest.TestCase):
    def test_modules(self):
        files = sorted(f for f in LIB.glob("*.py") if not f.name.startswith("._"))  # skip macOS metadata files on non-Apple drives
        self.assertTrue(files)
        for f in files:
            tree = ast.parse(f.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    self.assertNotIn(node.id, IO_NAMES, f"{f.name}:{node.lineno} uses {node.id}")
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "np":
                    self.assertNotIn(node.attr, IO_ATTRS, f"{f.name}:{node.lineno} uses np.{node.attr}")
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    mods = [a.name for a in node.names] + ([node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
                    self.assertFalse(IO_NAMES & {m.split(".")[0] for m in mods}, f"{f.name}:{node.lineno} imports {mods}")
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    self.assertNotIn("/Users/", node.value, f"{f.name}:{node.lineno} has an absolute path")
            for node in tree.body:
                value = node.value if isinstance(node, (ast.Assign, ast.AnnAssign)) else None
                self.assertNotIsInstance(value, MUTABLE, f"{f.name}:{node.lineno} defines mutable module state")
                if isinstance(node, ast.Global):
                    self.fail(f"{f.name}:{node.lineno} uses global")
            for node in ast.walk(tree):
                self.assertNotIsInstance(node, ast.Global, f"{f.name}: global statement")


if __name__ == "__main__":
    unittest.main()
