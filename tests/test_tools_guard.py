import os
import tempfile
import time
import unittest

from harness.context import trim
from harness.demo_tools import calculate, workspace_tools
from harness.guard import Approvals, allow_all, deny_all
from harness.tools import DANGEROUS, READ, WRITE, Tool, ToolRegistry
from harness.trace import Trace


class Calculator(unittest.TestCase):
    def test_arithmetic(self):
        for expr, want in (("12*(3+4)", "84"), ("2**10", "1024"), ("7/2", "3.5"), ("-3+5", "2"), ("10%4", "2"), ("6/3", "2")):
            self.assertEqual(calculate(expr), want, expr)

    def test_nothing_else_is_evaluated(self):
        for evil in ("__import__('os').system('id')", "open('/etc/passwd')", "().__class__", "x+1", "[1]*3", "'a'*3",
                     "True+1", "2**1000", "9**9**9", "1" + "+1" * 100, "a" * 300):
            with self.assertRaises(Exception, msg=evil):
                calculate(evil)


class Registry(unittest.TestCase):
    def reg(self, **kw):
        return ToolRegistry([Tool("t", "d", kw.get("fn", lambda x: x * 2), {"type": "object", "required": ["x"], "properties": {"x": {"type": "string"}}, "additionalProperties": False},
                                  timeout=kw.get("timeout", 2))])

    def test_check(self):
        r = self.reg()
        self.assertIsNone(r.check("t", {"x": "a"}))
        self.assertIn("Unknown tool 'nope'", r.check("nope", {}))
        self.assertIn("missing required 'x'", r.check("t", {}))
        self.assertIn("unexpected property", r.check("t", {"x": "a", "y": 1}))
        self.assertIn("Invalid", r.check("t", None))

    def test_execute_success_failure_timeout(self):
        self.assertEqual(self.reg().execute("t", {"x": "ab"}), ("abab", True))
        text, ok = self.reg(fn=lambda x: 1 / 0).execute("t", {"x": "a"})
        self.assertFalse(ok)
        self.assertIn("ZeroDivisionError", text)
        t0 = time.time()
        text, ok = self.reg(fn=lambda x: time.sleep(3), timeout=0.2).execute("t", {"x": "a"})
        self.assertFalse(ok)
        self.assertIn("timed out", text)
        self.assertLess(time.time() - t0, 1.5)

    def test_redaction_and_cap(self):
        text, _ = self.reg(fn=lambda x: "key AKIAABCDEFGHIJKLMNOP end").execute("t", {"x": "a"})
        self.assertNotIn("AKIA", text)
        text, _ = self.reg(fn=lambda x: "y" * 20000).execute("t", {"x": "a"})
        self.assertLess(len(text), 8100)
        self.assertIn("truncated", text)

    def test_registration_rules(self):
        with self.assertRaises(ValueError):
            ToolRegistry([Tool("a", "d", str), Tool("a", "d", str)])
        with self.assertRaises(ValueError):
            ToolRegistry([Tool("a", "d", str, risk="yolo")])


class Workspace(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        open(os.path.join(self.root, "a.txt"), "w").write("hello")
        self.tools = {t.name: t for t in workspace_tools(self.root)}

    def run_tool(self, tool_name, **args):
        return ToolRegistry(self.tools.values()).execute(tool_name, args)

    def test_normal_use(self):
        self.assertEqual(self.run_tool("read_file", path="a.txt"), ("hello", True))
        self.assertEqual(self.run_tool("write_note", name="n", text="x"), ("wrote n.txt", True))
        self.assertIn("n.txt", self.run_tool("list_files")[0])

    def test_sandbox(self):
        outside = os.path.join(tempfile.mkdtemp(), "o.txt")
        open(outside, "w").write("TOPSECRET")
        os.symlink(outside, os.path.join(self.root, "link.txt"))
        for path in ("../../etc/passwd", "/etc/passwd", "link.txt", "a.txt/../../x"):
            text, ok = self.run_tool("read_file", path=path)
            self.assertFalse(ok, path)
            self.assertNotIn("TOPSECRET", text)
        self.run_tool("write_note", name="../escape", text="x")
        self.assertFalse(os.path.exists(os.path.join(self.root, "..", "escape.txt")))

    def test_risk_levels(self):
        self.assertEqual({n: t.risk for n, t in self.tools.items()},
                         {"calculator": READ, "list_files": READ, "read_file": READ, "write_note": WRITE, "delete_file": DANGEROUS})


class ApprovalTests(unittest.TestCase):
    def tool(self, risk):
        return Tool("x", "d", str, risk=risk)

    def test_defaults(self):
        a = Approvals()
        self.assertTrue(a.decide(self.tool(READ), {})[0])
        self.assertFalse(a.decide(self.tool(WRITE), {})[0])
        self.assertFalse(a.decide(self.tool(DANGEROUS), {})[0])

    def test_approver_and_blocklist(self):
        a = Approvals(allow_all)
        self.assertTrue(a.decide(self.tool(DANGEROUS), {})[0])
        self.assertFalse(Approvals(allow_all, blocked=["x"]).decide(self.tool(READ), {})[0])
        seen = []
        Approvals(lambda t, args: seen.append((t.name, args)) or False).decide(self.tool(WRITE), {"k": 1})
        self.assertEqual(seen, [("x", {"k": 1})])
        self.assertTrue(Approvals(deny_all, auto=(READ, WRITE)).decide(self.tool(WRITE), {})[0])


class Context(unittest.TestCase):
    def msgs(self, n):
        out = [{"role": "user", "content": [{"text": "task"}]}]
        for i in range(n):
            out.append({"role": "assistant", "content": [{"toolUse": {"toolUseId": str(i), "name": "t", "input": {}}}]})
            out.append({"role": "user", "content": [{"toolResult": {"toolUseId": str(i), "content": [{"text": "r"}]}}]})
        return out

    def test_short_history_untouched(self):
        m = self.msgs(2)
        self.assertIs(trim(m, 12), m)

    def test_trim_keeps_task_and_pairing_and_does_not_mutate(self):
        m = self.msgs(20)
        t = trim(m, 7)
        self.assertEqual(t[0]["content"][0]["text"], "task")
        self.assertIn("omitted", t[0]["content"][-1]["text"])
        self.assertEqual(t[1]["role"], "assistant")
        self.assertEqual(len(m[0]["content"]), 1)                      # original untouched
        roles = [x["role"] for x in t]
        self.assertTrue(all(a != b for a, b in zip(roles, roles[1:])))  # still alternates


class TraceTests(unittest.TestCase):
    def test_redacts_and_writes(self):
        path = os.path.join(tempfile.mkdtemp(), "t.jsonl")
        t = Trace(path, clock=lambda: 1.0)
        t.event("x", text="AKIAABCDEFGHIJKLMNOP", n=1)
        self.assertNotIn("AKIA", open(path).read())
        self.assertEqual(t.kinds(), ["x"])


if __name__ == "__main__":
    unittest.main()
