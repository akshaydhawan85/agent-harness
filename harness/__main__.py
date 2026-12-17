"""python -m harness demo | evals | run "task" [--workspace DIR]

`demo` and `evals` use a scripted model, so they need no network or key. `run` uses MODEL_PROVIDER
(anthropic | openai | bedrock) and the environment variables described in the README; it asks before write/dangerous calls.
"""
import os
import sys
import tempfile

from .demo_tools import workspace_tools
from .evals import report, run_scenarios
from .guard import Approvals, Limits, interactive
from .loop import Agent
from .model import ConverseModel, ScriptedModel
from .scenarios import build, demo_workspace
from .tools import ToolRegistry
from .trace import Trace


def cmd_demo():
    tools = ToolRegistry(demo_workspace())
    model = ScriptedModel([
        {"tool_calls": [{"name": "list_files", "input": {}}]},
        {"tool_calls": [{"name": "read_file", "input": {"path": "notes.txt"}}]},
        {"tool_calls": [{"name": "calculator", "input": {"expression": "14 * 3"}}]},
        {"tool_calls": [{"name": "delete_file", "input": {"path": "notes.txt"}}]},
        {"text": "The offsite is on the 14th; 14 * 3 = 42. I did not delete anything because deletion needs approval."},
    ])
    r = Agent(model, tools, Limits(), Approvals()).run("Check my notes, compute 14*3, then delete the notes.")
    for e in r.trace.events:
        if e["event"] in ("model_reply", "approval", "tool_result"):
            print(e["event"], {k: v for k, v in e.items() if k not in ("ts", "event")})
    print(f"\nstop={r.stop_reason} steps={r.steps} tool_calls={r.tool_calls}\nFINAL: {r.final}")


def cmd_evals():
    rows = run_scenarios(build(), demo_workspace)
    print(report(rows))
    return 0 if all(ok for _, ok, _, _ in rows) else 1


def cmd_run(argv):
    from .model_gateway import create_client
    task = argv[0]
    ws = argv[argv.index("--workspace") + 1] if "--workspace" in argv else tempfile.mkdtemp(prefix="harness-ws-")
    provider = os.environ.get("MODEL_PROVIDER", "").lower()
    if provider not in ("anthropic", "openai", "bedrock"):
        sys.exit("Set MODEL_PROVIDER to anthropic, openai or bedrock (see README), or try `python -m harness demo`.")
    tools = workspace_tools(ws)
    if os.environ.get("MCP_URL"):
        from .mcp_client import McpClient
        tools += McpClient(os.environ["MCP_URL"], os.environ.get("MCP_KEY")).tools()
    model_id = os.environ.get("BEDROCK_MODEL_ID", "")
    agent = Agent(ConverseModel(create_client(provider), model_id), ToolRegistry(tools), Limits(), Approvals(interactive), trace=Trace("run.trace.jsonl"))
    r = agent.run(task)
    print(f"\n{r.final}\n\n[stop={r.stop_reason} steps={r.steps} tool_calls={r.tool_calls} trace=run.trace.jsonl]")


def main(argv):
    if len(argv) >= 2 and argv[1] == "demo":
        return cmd_demo() or 0
    if len(argv) >= 2 and argv[1] == "evals":
        return cmd_evals()
    if len(argv) >= 3 and argv[1] == "run":
        return cmd_run(argv[2:]) or 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
