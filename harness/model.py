"""Models the agent loop can talk to.

Internal message format = Amazon Bedrock Converse blocks (plain JSON, so runs can be checkpointed):
  {"role": "user"|"assistant", "content": [{"text": ...} | {"toolUse": {...}} | {"toolResult": {...}}]}
"""
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass
class ModelReply:
    text: str = ""
    tool_calls: list = field(default_factory=list)
    usage: dict = field(default_factory=dict)          # {"inputTokens": int, "outputTokens": int} when known


class Model:
    def generate(self, system: str, messages: list, tools: list) -> ModelReply:
        raise NotImplementedError


class ScriptedModel(Model):
    """Deterministic model for tests, evals in CI and offline demos.

    `script` is a list of steps. A step is a dict {"text": str, "tool_calls": [{"name", "input"}]} or a callable
    `(messages) -> dict`. Running past the end of the script is an error, so a looping agent fails loudly.
    """

    def __init__(self, script):
        self.script, self.i, self.seen = list(script), 0, []

    def generate(self, system, messages, tools):
        self.seen.append({"system": system, "messages": list(messages), "tools": [t["name"] for t in tools]})
        if self.i >= len(self.script):
            raise RuntimeError("scripted model ran out of steps")
        step = self.script[self.i]
        self.i += 1
        step = step(messages) if callable(step) else step
        calls = [ToolCall(f"call_{self.i}_{n}", c["name"], c.get("input", {})) for n, c in enumerate(step.get("tool_calls", []))]
        return ModelReply(step.get("text", ""), calls, {"inputTokens": 0, "outputTokens": 0})


class ConverseModel(Model):
    """Any client with a Bedrock-style `converse()`: boto3's bedrock-runtime, or `model_gateway.create_client(...)`
    for Anthropic / OpenAI."""

    def __init__(self, client, model_id="", max_tokens=1024, temperature=0.0):
        self.client, self.model_id, self.max_tokens, self.temperature = client, model_id, max_tokens, temperature

    def generate(self, system, messages, tools):
        kwargs = {"modelId": self.model_id, "messages": messages, "system": [{"text": system}],
                  "inferenceConfig": {"maxTokens": self.max_tokens, "temperature": self.temperature}}
        if tools:
            kwargs["toolConfig"] = {"tools": [{"toolSpec": {"name": t["name"], "description": t["description"],
                                                           "inputSchema": {"json": t["inputSchema"]}}} for t in tools]}
        resp = self.client.converse(**kwargs)
        reply = ModelReply(usage=resp.get("usage", {}))
        for block in resp["output"]["message"]["content"]:
            if "text" in block:
                reply.text += block["text"]
            elif "toolUse" in block:
                tu = block["toolUse"]
                reply.tool_calls.append(ToolCall(tu["toolUseId"], tu["name"], tu.get("input") or {}))
        return reply
