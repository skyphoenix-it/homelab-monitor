"""Static MCP contract checks that do not require importing the MCP SDK."""
import ast
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


def _is_mcp_tool(node):
    for decorator in node.decorator_list:
        call = decorator if isinstance(decorator, ast.Call) else None
        func = call.func if call else decorator
        if (isinstance(func, ast.Attribute) and func.attr == "tool" and
                isinstance(func.value, ast.Name) and func.value.id == "mcp"):
            return True
    return False


class TestMCPBenchmarkContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tree = ast.parse((ROOT / "mcp" / "server.py").read_text(encoding="utf-8"))
        cls.tools = {
            node.name: node for node in cls.tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_mcp_tool(node)
        }

    def test_benchmark_tools_are_read_only(self):
        benchmark_tools = {name for name in self.tools if "benchmark" in name}
        self.assertEqual(benchmark_tools, {"get_benchmarks", "get_benchmark"})
        forbidden = ("start", "run", "cancel", "delete", "update", "restart", "unload")
        self.assertFalse(any(name.startswith(forbidden) for name in benchmark_tools))

    def test_target_filter_is_exposed(self):
        args = [arg.arg for arg in self.tools["get_benchmarks"].args.args]
        self.assertEqual(args, ["range", "model", "target_id"])

    def test_entity_cost_uses_server_compatible_parameter_name(self):
        args = [arg.arg for arg in self.tools["get_entity_cost"].args.args]
        self.assertEqual(args, ["name", "entity_kind", "range"])


if __name__ == "__main__":
    unittest.main()
