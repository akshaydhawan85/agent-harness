"""Run limits and approval policy. Everything that can stop or restrict an agent lives here."""
from dataclasses import dataclass

from .tools import DANGEROUS, READ, WRITE


@dataclass
class Limits:
    max_steps: int = 10
    max_tool_calls: int = 20
    max_seconds: float = 120.0
    max_total_tokens: int = 0            # 0 = unlimited; only enforced when the model reports usage
    repeat_limit: int = 2                # an identical call allowed this many times, then refused
    loop_limit: int = 4                  # refused repeats before the run is stopped as a loop


def deny_all(tool, args):
    return False


def allow_all(tool, args):
    return True


def interactive(tool, args):                                 # for the CLI: ask a human
    print(f"\nThe agent wants to run {tool.name}({args}) [{tool.risk}]")
    return input("Allow? [y/N] ").strip().lower() == "y"


class Approvals:
    """Decide whether a call may run. By default: reads are automatic, writes and dangerous calls need approval.

    `auto` lists risk levels that never ask. `approver(tool, args) -> bool` is consulted for the rest; with no approver
    everything that needs approval is refused (safe for unattended runs).
    """

    def __init__(self, approver=deny_all, auto=(READ,), blocked=()):
        self.approver, self.auto, self.blocked = approver, set(auto), set(blocked)

    def decide(self, tool, args):
        """Return (allowed, reason)."""
        if tool.name in self.blocked:
            return False, "this tool is blocked by policy"
        if tool.risk in self.auto:
            return True, "auto"
        if self.approver(tool, args):
            return True, "approved"
        return False, f"a {tool.risk}-risk call needs human approval and it was not granted"
