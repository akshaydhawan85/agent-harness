"""Tools the agent may call, with validation, timeouts, redaction and size caps built in."""
import threading
from dataclasses import dataclass, field

from .redact import redact
from .schema import validate

READ, WRITE, DANGEROUS = "read", "write", "dangerous"      # risk levels; the guard decides what needs approval
MAX_RESULT_CHARS = 8000


@dataclass
class Tool:
    name: str
    description: str
    fn: object                       # fn(**arguments) -> str
    schema: dict = field(default_factory=lambda: {"type": "object", "properties": {}})
    risk: str = READ
    timeout: float = 10.0

    def spec(self):
        return {"name": self.name, "description": self.description, "inputSchema": self.schema}


class ToolRegistry:
    def __init__(self, tools=()):
        self.tools = {}
        for t in tools:
            self.add(t)

    def add(self, tool: Tool):
        if tool.name in self.tools:
            raise ValueError(f"duplicate tool '{tool.name}'")
        if tool.risk not in (READ, WRITE, DANGEROUS):
            raise ValueError(f"tool '{tool.name}': unknown risk '{tool.risk}'")
        self.tools[tool.name] = tool

    def specs(self):
        return [t.spec() for t in self.tools.values()]

    def check(self, name, args):
        """Return an error message for the model, or None if the call is well-formed."""
        tool = self.tools.get(name)
        if tool is None:
            return f"Unknown tool '{name}'. Available tools: {', '.join(sorted(self.tools)) or 'none'}."
        problems = validate(args if isinstance(args, dict) else None, tool.schema)
        if problems:
            return "Invalid arguments: " + "; ".join(problems[:5])
        return None

    def execute(self, name, args):
        """Run the tool with a deadline. Returns (text, ok). Never raises."""
        tool = self.tools[name]
        box = {}

        def run():
            try:
                box["out"] = str(tool.fn(**args))
            except Exception as exc:                       # tool bugs become messages the model can react to
                box["err"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        t = threading.Thread(target=run, daemon=True)
        t.start()
        t.join(tool.timeout)
        if t.is_alive():
            return f"Tool '{name}' timed out after {tool.timeout:g}s.", False
        if "err" in box:
            return f"Tool '{name}' failed: {box['err']}", False
        text, _ = redact(box["out"])
        if len(text) > MAX_RESULT_CHARS:
            text = text[:MAX_RESULT_CHARS] + f"\n[truncated {len(text) - MAX_RESULT_CHARS} characters]"
        return text, True
