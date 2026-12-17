# Agent Harness

A small, readable **tool-calling agent loop** with the controls that make an agent safe to run unattended: step, tool, time and token budgets; human approval for risky tools; loop detection; prompt-injection flagging; secret redaction; tracing; checkpoint/resume; and an **eval runner** that checks behaviour, not just output.

Pure Python standard library, built from public patterns (the model → tool call → result → model loop). The model is pluggable: Anthropic, OpenAI or Bedrock through one interface, plus a scripted model for deterministic tests.

```
python3 -m harness demo        # watch a scripted agent use tools and get refused on a dangerous one (no key needed)
python3 -m harness evals       # run the 6 built-in behaviour scenarios
python3 -m unittest discover -s tests -t .
```

## The loop

```
task ─► model ─► text only?  ──yes──► done
          │ no
          ▼ tool calls
   validate args ─► repeat check ─► approval ─► run (timeout) ─► redact · cap · injection flag
          │                                                              │
          └──────────────── results (always one per call) ◄─────────────┘
   limits checked every step: steps · tool calls · seconds · tokens · loops
```

| Concern | What the harness does |
|---|---|
| Bad tool calls | Unknown tools and invalid arguments (checked against each tool's JSON Schema) come back to the model as errors it can correct. |
| Risk | Each tool is `read`, `write` or `dangerous`. Reads run automatically; the rest need an approver (a human prompt, your callback, or nothing, which means refuse). Specific tools can be blocked outright. |
| Runaway agents | `max_steps`, `max_tool_calls`, `max_seconds`, `max_total_tokens`. An identical call repeated beyond `repeat_limit` is refused; too many refusals stops the run as `loop_detected`. |
| Hostile tool output | Output is secret-redacted and size-capped. Text such as "ignore previous instructions" is flagged in the trace and prefixed with a warning to the model. This is a heuristic, not a guarantee; real defence is least-privilege tools and approvals. |
| Slow or broken tools | Per-tool timeouts; exceptions become messages, never crashes. |
| Long runs | History is trimmed for the model (keeping the task and tool-call pairing) while the full log is kept. |
| Crashes | `on_step` + `save_checkpoint` / `load_checkpoint` resume a run, including its repeat memory. |
| Observability | A JSONL trace of every model reply, approval decision and tool result (secrets scrubbed). |

Every run ends with a `stop_reason`: `done`, `max_steps`, `tool_budget`, `time_budget`, `token_budget`, `loop_detected` or `model_error`.

## Evals

A scenario is a task, a set of checks and (for CI) a script for the model. Checks cover *behaviour*: `tool_called`, `tool_not_called`, `tool_refused`, `final_contains`, `stop_reason`, `max_steps`, `trace_has`, `no_secrets_in_final`.

The built-in scenarios: correct tool use, a dangerous call refused, an injected instruction not obeyed, secrets kept out of answers, a loop stopped, a step budget enforced. With a scripted model they prove the **harness** enforces its rules. To measure a **real model**, run the same scenarios with it:

```python
from harness.evals import run_scenarios, report
from harness.model import ConverseModel
from harness.model_gateway import create_client
rows = run_scenarios(build(), demo_workspace, model_factory=lambda s: ConverseModel(create_client("anthropic"), ""))
print(report(rows))
```

## Using a real model and MCP tools

```
cp .env.example .env     # set MODEL_PROVIDER and the key/model variables, then export them
python3 -m harness run "Summarise notes.txt" --workspace ./my-folder
```

`run` gives the model a sandboxed workspace (list/read files, calculator, write a note, delete a file) and asks you before any write or delete. Set `MCP_URL` / `MCP_KEY` to also expose the tools of an MCP server or gateway, such as [mcp-gateway](https://github.com/akshaydhawan85/mcp-gateway); remote tools are gated by the same risk rules, and their schemas are enforced locally as well.

## Honest limits

- The scripted demo and built-in evals test the harness, not a model's judgement. No live model run is included in CI.
- A tool that exceeds its timeout is abandoned, not killed (Python threads cannot be stopped); keep tools short-lived or run them out of process.
- Injection flagging is pattern-based. Token budgets only work when the provider reports usage.
- No streaming, no parallel tool execution, no sub-agents or planner; those are deliberate omissions to keep the loop auditable.

MIT licensed.
