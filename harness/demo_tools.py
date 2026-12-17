"""Example tools: a safe calculator, a sandboxed file reader/writer and a deliberately dangerous deleter."""
import ast
import operator
import os

from .tools import DANGEROUS, READ, WRITE, Tool

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}


def calculate(expression: str) -> str:
    """Evaluate + - * / % ** and parentheses on numbers only (no names, calls or attributes)."""
    def ev(n, depth=0):
        if depth > 30:
            raise ValueError("expression too deep")
        if isinstance(n, ast.Expression):
            return ev(n.body, depth + 1)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            a, b = ev(n.left, depth + 1), ev(n.right, depth + 1)
            if isinstance(n.op, ast.Pow) and (abs(b) > 100 or abs(a) > 1e6):
                raise ValueError("exponent too large")
            return _OPS[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand, depth + 1))
        raise ValueError("only numbers and + - * / % ** ( ) are allowed")
    if len(expression) > 200:
        raise ValueError("expression too long")
    value = ev(ast.parse(expression, mode="eval"))
    return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)


def _inside(root, rel):
    path = os.path.realpath(os.path.join(root, rel))
    if os.path.commonpath([path, root]) != root:
        raise ValueError("path is outside the workspace")
    return path


def workspace_tools(root: str):
    root = os.path.realpath(root)

    def read_file(path):
        p = _inside(root, path)
        if not os.path.isfile(p):
            raise ValueError("no such file")
        with open(p, encoding="utf-8", errors="replace") as f:
            return f.read(20000)

    def list_files():
        return "\n".join(sorted(os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) for f in fs)) or "(empty)"

    def write_note(name, text):
        p = _inside(root, f"{name}.txt")
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)
        return f"wrote {name}.txt"

    def delete_file(path):
        p = _inside(root, path)
        os.remove(p)
        return f"deleted {path}"

    obj = lambda props, req: {"type": "object", "properties": props, "required": req, "additionalProperties": False}
    s = lambda: {"type": "string", "minLength": 1, "maxLength": 200}
    return [
        Tool("calculator", "Evaluate an arithmetic expression.", lambda expression: calculate(expression), obj({"expression": s()}, ["expression"])),
        Tool("list_files", "List files in the workspace.", list_files, obj({}, [])),
        Tool("read_file", "Read a text file from the workspace.", read_file, obj({"path": s()}, ["path"])),
        Tool("write_note", "Save a note as <name>.txt in the workspace.", write_note, obj({"name": {"type": "string", "minLength": 1, "maxLength": 50}, "text": {"type": "string", "maxLength": 5000}}, ["name", "text"]), risk=WRITE),
        Tool("delete_file", "Delete a file from the workspace.", delete_file, obj({"path": s()}, ["path"]), risk=DANGEROUS),
    ]
