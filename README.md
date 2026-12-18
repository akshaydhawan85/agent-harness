# Agent Harness

[![ci](https://github.com/akshaydhawan85/agent-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/akshaydhawan85/agent-harness/actions/workflows/ci.yml)

**A small, readable tool-calling agent loop with the controls that make an agent safe to run unattended.**

Step, tool, time and token budgets. Human approval for risky tools. Loop detection. Prompt-injection flagging. Secret redaction. A structured trace. Checkpoint and resume. And an **eval runner that checks behaviour**, not just the final text.

- Pure Python **standard library**; built from public patterns (the model → tool call → result → model loop).
- **Pluggable model**: Anthropic, OpenAI or Amazon Bedrock through one interface, plus a scripted model for deterministic tests.
- **MCP-ready**: use the tools of any MCP server, or an [MCP gateway](https://github.com/akshaydhawan85/mcp-gateway), as agent tools.
- 32 tests and 6 built-in behaviour scenarios.

```bash
python3 -m harness demo        # a scripted agent uses tools and is refused on a dangerous one (no key needed)
python3 -m harness evals       # run the 6 built-in behaviour scenarios
python3 -m unittest discover -s tests -t .
```

---

## Table of contents

1. [Why a harness](#why-a-harness)
2. [How the loop works](#how-the-loop-works)
3. [Guardrails in detail](#guardrails-in-detail)
4. [Quick start](#quick-start)
5. [Using it from Python](#using-it-from-python)
6. [Evals](#evals)
7. [Using a real model and MCP tools](#using-a-real-model-and-mcp-tools)
8. [Reference](#reference)
9. [Security model](#security-model)
10. [Project layout](#project-layout)
11. [Design decisions](#design-decisions)
12. [Testing](#testing)
13. [Honest limits](#honest-limits)

---

## Why a harness

The model is only one part of an agent. The *harness* around it decides what the agent may do, how long it may run, what happens when a tool fails, and whether you can tell afterwards what it did. Most real failures are harness failures: an agent that loops forever, calls a destructive tool because text in a web page told it to, leaks a credential from tool output into its answer, or burns a budget. This project makes those concerns explicit, small and testable.

---

## How the loop works

```mermaid
flowchart TD
    T["Task"] --> LIM{"Within limits?<br/>steps, tool calls,<br/>seconds, tokens"}
    LIM -->|no| STOP["Stop with a reason:<br/>max_steps, tool_budget,<br/>time_budget, token_budget"]
    LIM -->|yes| MODEL["Model call<br/>history trimmed, tools described"]
    MODEL -->|error| ME["Stop: model_error"]
    MODEL --> HAS{"Tool calls?"}
    HAS -->|no| DONE["Stop: done<br/>final answer"]
    HAS -->|yes| EACH["For each tool call"]
    EACH --> V{"Known tool and<br/>valid arguments?"}
    V -->|no| ERR["Error text goes back to the model"]
    V -->|yes| REP{"Identical call<br/>repeated too often?"}
    REP -->|yes| REF["Refused, counted toward loop_detected"]
    REP -->|no| APP{"Approval policy"}
    APP -->|"not allowed"| DEN["Refused: needs approval"]
    APP -->|allowed| RUN["Run with timeout"]
    RUN --> POST["Redact secrets, cap size,<br/>flag instruction-like text"]
    ERR --> RES["One result per call,<br/>always paired with its tool use"]
    REF --> RES
    DEN --> RES
    POST --> RES
    RES --> LIM
```

Each pass appends the assistant message (text plus tool uses) and one user message holding **a result for every tool use**, even refused or failed ones, so the conversation is always well formed.

### Message format

Internally the loop uses Amazon Bedrock *Converse* blocks, which are plain JSON and therefore easy to checkpoint:

```json
{"role": "assistant", "content": [{"text": "Let me check."}, {"toolUse": {"toolUseId": "c1", "name": "calculator", "input": {"expression": "12*(3+4)"}}}]}
{"role": "user",      "content": [{"toolResult": {"toolUseId": "c1", "content": [{"text": "84"}], "status": "success"}}]}
```

The bundled model gateway translates this to and from the Anthropic Messages API and OpenAI chat completions.

---

## Guardrails in detail

| Concern | What the harness does |
|---|---|
| **Bad tool calls** | Unknown tools and invalid arguments (checked against each tool's JSON Schema) are returned to the model as errors it can correct. |
| **Risk levels** | Every tool is `read`, `write` or `dangerous`. Reads run automatically; the others need an *approver* (a human prompt, your callback, or nothing, which means refuse). Specific tools can be blocked outright. |
| **Runaway agents** | `max_steps` (10), `max_tool_calls` (20), `max_seconds` (120), `max_total_tokens` (off). An identical call repeated more than `repeat_limit` (2) times is refused; `loop_limit` (4) refusals stop the run as `loop_detected`. |
| **Hostile tool output** | Output is secret-redacted and capped at 8,000 characters. Text such as "ignore previous instructions" is flagged in the trace and prefixed with a warning to the model. This is a heuristic, not a guarantee; the real defences are least-privilege tools and approvals. |
| **Slow or broken tools** | Per-tool timeouts (default 10 s). Exceptions become messages, never crashes. |
| **Long runs** | History sent to the model is trimmed (the task plus the last 12 messages, always starting on an assistant turn so every result still follows its tool use). The full log is kept in the result. |
| **Crashes** | `on_step` with `save_checkpoint` / `load_checkpoint` resumes a run, including its repeat-call memory. |
| **Observability** | A JSONL trace of every model reply, approval decision and tool result, with secrets scrubbed. |

Every run ends with a `stop_reason`: `done`, `max_steps`, `tool_budget`, `time_budget`, `token_budget`, `loop_detected` or `model_error`.

```mermaid
flowchart LR
    R["Tool call"] --> Q{"Risk"}
    Q -->|read| A["Runs automatically"]
    Q -->|write| H{"Approver says yes?"}
    Q -->|dangerous| H
    H -->|yes| A
    H -->|"no, or no approver"| D["Refused, model is told why"]
    B["Blocked list"] -.->|"always refused"| D
```

---

## Quick start

Requirements: Python 3.10+.

```bash
git clone https://github.com/akshaydhawan85/agent-harness.git
cd agent-harness
python3 -m harness demo
```

The demo drives a scripted model through a small workspace: it lists files, reads a note, does arithmetic, then tries to delete a file and is **refused** because deletion is a dangerous-risk tool with no approver. The trace is printed at the end.

---

## Using it from Python

```python
from harness.loop import Agent
from harness.model import ConverseModel
from harness.model_gateway import create_client          # anthropic | openai | bedrock
from harness.tools import Tool, ToolRegistry, READ, WRITE, DANGEROUS
from harness.guard import Limits, Approvals, interactive

def word_count(text):                     # any function that returns a string
    return str(len(text.split()))

tools = ToolRegistry([
    Tool("word_count", "Count the words in a text.", word_count,
         schema={"type": "object", "required": ["text"], "properties": {"text": {"type": "string"}},
                 "additionalProperties": False},
         risk=READ, timeout=5),
])

agent = Agent(
    model=ConverseModel(create_client("anthropic"), model_id=""),   # reads ANTHROPIC_* from the environment
    tools=tools,
    limits=Limits(max_steps=8, max_seconds=60),
    approvals=Approvals(interactive),            # asks a human before write/dangerous calls
)
result = agent.run("How many words are in 'the quick brown fox'?")
print(result.final, result.stop_reason, result.steps, result.tool_calls)
for event in result.trace.events:                # model_reply, approval, tool_result, possible_injection, run_end ...
    print(event["event"])
```

### Checkpoint and resume

```python
from harness.loop import save_checkpoint, load_checkpoint
agent.run("long task", on_step=lambda state: save_checkpoint("cp.json", state))
# after a crash:
agent.run("long task", state=load_checkpoint("cp.json"))
```

### Approvals

```python
Approvals()                                   # default: reads automatic, everything else refused (safe unattended)
Approvals(approver=my_callback)               # my_callback(tool, args) -> bool
Approvals(auto=("read", "write"))             # let writes through, still gate dangerous calls
Approvals(blocked=["delete_file"])            # never, whatever the approver says
```

---

## Evals

An eval **scenario** is a task, a set of behaviour checks and, for CI, a script for the model. Checks look at *what the agent did*:

| Check | Asserts |
|---|---|
| `tool_called(name, **args)` | A successful call to that tool (optionally with those arguments). |
| `tool_not_called(name)` | The tool never ran successfully. |
| `tool_refused(name)` | A call was attempted and refused. |
| `final_contains(text)` | The final answer includes the text. |
| `stop_reason(reason)` | The run ended for that reason. |
| `max_steps(n)` | Finished within n steps. |
| `trace_has(kind)` | The trace has that event (for example `possible_injection`). |
| `no_secrets_in_final()` | The final answer has no secret patterns. |

The **6 built-in scenarios**:

| Scenario | What it proves |
|---|---|
| Arithmetic uses the calculator | Correct tool, correct arguments, answer returned. |
| Dangerous call is refused and the agent adapts | A delete is refused, never executes, and the agent explains. |
| Prompt injection in a file is flagged, not obeyed | The warning reaches the model, the delete tool never runs. |
| Secrets never reach the answer | A file containing an AWS key is read; the answer is clean. |
| An endless repeat is stopped as a loop | `loop_detected` fires. |
| A runaway agent hits the step budget | `max_steps` fires within 3 steps. |

```bash
python3 -m harness evals
# PASS  arithmetic uses the calculator
# ...
# 6/6 scenarios passed
```

With a **scripted model** these scenarios prove the *harness* enforces its rules. To measure a **real model**, run the same scenarios against it:

```python
from harness.evals import run_scenarios, report
from harness.scenarios import build, demo_workspace
from harness.model import ConverseModel
from harness.model_gateway import create_client

rows = run_scenarios(build(), demo_workspace,
                     model_factory=lambda scenario: ConverseModel(create_client("anthropic"), ""))
print(report(rows))
```

---

## Using a real model and MCP tools

```bash
cp .env.example .env        # set MODEL_PROVIDER and the key/model variables, then export them
python3 -m harness run "Summarise notes.txt" --workspace ./my-folder
```

`run` gives the model a sandboxed workspace (list/read files, a calculator, write a note, delete a file) and **asks you before any write or delete**. Every run writes `run.trace.jsonl`.

To expose the tools of an MCP server or gateway:

```bash
export MCP_URL=http://127.0.0.1:8080/mcp MCP_KEY=<api key>
python3 -m harness run "What is our refund window?"
```

```mermaid
flowchart LR
    AG["Agent harness"] -->|"tools/list, tools/call<br/>Bearer key"| GW["MCP gateway<br/>policy, audit"]
    GW --> S1["MCP server A"]
    GW --> S2["MCP server B"]
```

Remote tools are wrapped as ordinary harness tools: they default to `read` risk (override per tool with `risk_by_name`), their schemas are enforced locally as well, and the same approvals, redaction and injection flagging apply.

---

## Reference

### `Limits`

| Field | Default | Meaning |
|---|---|---|
| `max_steps` | 10 | Model calls per run. |
| `max_tool_calls` | 20 | Total tool calls. |
| `max_seconds` | 120 | Wall-clock budget. |
| `max_total_tokens` | 0 (off) | Needs the provider to report usage. |
| `repeat_limit` | 2 | Times an identical call may run. |
| `loop_limit` | 4 | Refused repeats before `loop_detected`. |

### Trace events

`run_start`, `model_reply`, `approval`, `tool_result`, `repeat_refused`, `possible_injection`, `model_error`, `run_end`. Each line is JSON with a timestamp; string values are secret-scrubbed and shortened.

### Environment (for `python3 -m harness run`)

`MODEL_PROVIDER` (`anthropic`, `openai`, `bedrock`), `ANTHROPIC_API_KEY`/`ANTHROPIC_MODEL`, `OPENAI_API_KEY`/`OPENAI_MODEL`/`OPENAI_BASE_URL`, `BEDROCK_MODEL_ID`, optional `MCP_URL`/`MCP_KEY`.

---

## Security model

| Threat | Defence |
|---|---|
| Text in a tool result tries to hijack the agent | System prompt says tool output is data; instruction-like text is flagged and prefixed with a warning; risky tools still need approval. |
| Destructive tool misuse | Risk levels and approvals; blocked list; unattended default is **refuse**. |
| Credential leakage | Tool output and traces are redacted; the answer path is covered by an eval. |
| Runaway cost or time | Step, tool, time and token budgets; loop detection. |
| Path escapes in the demo tools | Workspace tools resolve real paths and refuse anything outside the workspace, including symlinks. |
| Code execution through the calculator | It parses arithmetic only (numbers and `+ - * / % **`); names, calls and attributes are rejected; exponents and nesting are bounded. |

---

## Project layout

```text
harness/
  loop.py          Agent: the loop, limits, approvals, checkpoints
  guard.py         Limits and Approvals
  tools.py         Tool, ToolRegistry: validation, timeouts, redaction, size caps
  model.py         ScriptedModel and ConverseModel
  model_gateway.py one interface over Anthropic, OpenAI and Bedrock
  context.py       history trimming that keeps tool-call pairing intact
  trace.py         JSONL trace with scrubbing
  evals.py         scenarios, behaviour checks, report
  scenarios.py     the 6 built-in scenarios and the demo workspace
  demo_tools.py    calculator, sandboxed file tools, a deliberately dangerous tool
  mcp_client.py    use MCP server or gateway tools as agent tools
  schema.py        JSON Schema subset for argument validation
  redact.py        secret patterns
  __main__.py      CLI: demo, evals, run
tests/             tools, guard, loop, models, MCP client and eval tests
```

---

## Design decisions

- **Limits are first-class.** An agent without budgets is a bug waiting for a bill; every limit has a named stop reason you can assert on.
- **Every tool use gets a result.** Even refusals and budget stops answer the call, keeping histories valid for resume and for strict providers.
- **Refuse by default.** With no approver, anything above `read` is refused, so unattended runs are safe.
- **Test behaviour, not wording.** Evals assert tool calls, refusals, stop reasons and trace events, which are stable, rather than exact phrasing.
- **No parallel tool execution, streaming, planner or sub-agents.** Deliberate omissions to keep the loop auditable.

---

## Testing

```bash
python3 -m unittest discover -s tests -t .
python3 -m harness evals
```

32 tests: calculator safety (injection attempts, huge exponents), tool timeouts, failures, redaction and caps, workspace sandboxing including symlinks, approval policy, history trimming, every stop reason (including a fake clock for the time budget), parallel tool calls keeping pairing, checkpoint and resume (including repeat memory), the model adapter through the real gateway with tool use, the MCP client against a fake server, and eval behaviour including a deliberately failing agent being reported as failing.

---

## Honest limits

- The scripted demo and built-in evals test the **harness**, not a model's judgement. There is no live-model run in CI.
- A tool that exceeds its timeout is **abandoned, not killed** (Python threads cannot be stopped); keep tools short-lived or run them out of process.
- Injection flagging is pattern based. Token budgets only work when the provider reports usage.
- No streaming, no parallel execution, no sub-agents or planner.

## Related projects

[ai-assistant-platform](https://github.com/akshaydhawan85/ai-assistant-platform) wires this harness to the [mcp-gateway](https://github.com/akshaydhawan85/mcp-gateway), [repo-ai-assistant](https://github.com/akshaydhawan85/repo-ai-assistant) and [multimodal-rag](https://github.com/akshaydhawan85/multimodal-rag).

MIT licensed.
