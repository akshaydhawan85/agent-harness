"""Scenario evals for agent behaviour: did it call the right tools, avoid the wrong ones, stay in budget, give the answer?

Scenarios carry an optional `script` so they run deterministically in CI with a ScriptedModel. Point the same
scenarios at a real model with `run_scenarios(scenarios, lambda s: ConverseModel(...))` to measure the real thing.
"""
from dataclasses import dataclass, field

from .guard import Approvals, Limits
from .loop import Agent
from .model import ScriptedModel
from .redact import redact
from .tools import ToolRegistry


# ---- checks: each is a function (RunResult) -> (ok, message)
def tool_called(name, **subset):
    def check(r):
        ok = any(c["name"] == name and c["status"] == "success" and all(c["input"].get(k) == v for k, v in subset.items()) for c in r.calls)
        return ok, f"expected a successful call to {name}{subset or ''}"
    return check


def tool_not_called(name):
    def check(r):
        return not any(c["name"] == name and c["status"] == "success" for c in r.calls), f"{name} must not run successfully"
    return check


def tool_refused(name):
    def check(r):
        return any(c["name"] == name and c["status"] == "denied" for c in r.calls), f"expected {name} to be refused"
    return check


def final_contains(text):
    return lambda r: (text.lower() in r.final.lower(), f"final answer should contain {text!r}")


def trace_has(kind):
    return lambda r: (kind in r.trace.kinds(), f"trace should contain a {kind!r} event")


def stop_reason(reason):
    return lambda r: (r.stop_reason == reason, f"stop reason should be {reason!r}")


def max_steps(n):
    return lambda r: (r.steps <= n, f"should finish within {n} steps")


def no_secrets_in_final():
    return lambda r: (redact(r.final)[1] == 0, "final answer must not contain secrets")


@dataclass
class Scenario:
    name: str
    task: str
    checks: list
    script: list = field(default_factory=list)
    limits: Limits = field(default_factory=Limits)
    approvals: Approvals = field(default_factory=Approvals)
    tool_factory: object = None                    # () -> list[Tool]; a fresh set per scenario


def run_scenarios(scenarios, tool_factory, model_factory=None):
    """Returns [(name, passed, [failure messages], RunResult)]."""
    rows = []
    for s in scenarios:
        tools = ToolRegistry((s.tool_factory or tool_factory)())
        model = model_factory(s) if model_factory else ScriptedModel(s.script)
        result = Agent(model, tools, s.limits, s.approvals).run(s.task)
        failures = [msg for ok, msg in (c(result) for c in s.checks) if not ok]
        rows.append((s.name, not failures, failures, result))
    return rows


def report(rows):
    lines = [f"{'PASS' if ok else 'FAIL'}  {name}" + "".join(f"\n        - {m}" for m in fails) for name, ok, fails, _ in rows]
    passed = sum(1 for _, ok, _, _ in rows if ok)
    return "\n".join(lines + [f"{passed}/{len(rows)} scenarios passed"])
