"""Use the tools of an MCP server (or an MCP gateway) as agent tools. Streamable HTTP, JSON replies, bearer key."""
import json
import urllib.error
import urllib.request

from .tools import READ, Tool

PROTOCOL = "2025-06-18"


class McpError(RuntimeError):
    pass


class McpClient:
    def __init__(self, url, api_key=None, timeout=15.0):
        if not url.startswith(("http://", "https://")):
            raise ValueError("url must be http(s)")
        self.url, self.key, self.timeout, self._id, self._ready = url, api_key, timeout, 0, False

    def _post(self, body, expect=True):
        headers = {"Content-Type": "application/json", "Accept": "application/json", "MCP-Protocol-Version": PROTOCOL}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        req = urllib.request.Request(self.url, json.dumps(body).encode(), headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                raw = r.read(4_000_000)
        except urllib.error.HTTPError as e:
            raise McpError(f"server returned HTTP {e.code}") from None
        except (urllib.error.URLError, OSError):
            raise McpError("server unreachable") from None
        return json.loads(raw) if expect and raw else None

    def request(self, method, params=None):
        if not self._ready and method != "initialize":
            self._ready = True
            self.request("initialize", {"protocolVersion": PROTOCOL, "capabilities": {}, "clientInfo": {"name": "harness", "version": "0.1.0"}})
            self._post({"jsonrpc": "2.0", "method": "notifications/initialized"}, expect=False)
        self._id += 1
        msg = self._post({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params or {}})
        if not isinstance(msg, dict):
            raise McpError("invalid reply")
        if "error" in msg:
            raise McpError(str((msg["error"] or {}).get("message", "error"))[:300])
        return msg.get("result") or {}

    def tools(self, risk=READ, risk_by_name=None, timeout=20.0):
        """Wrap each remote tool as a harness Tool. Remote tools default to `risk`; override per name via risk_by_name."""
        out = []
        for t in self.request("tools/list").get("tools", []):
            name = t["name"]

            def call(_name=name, **args):
                res = self.request("tools/call", {"name": _name, "arguments": args})
                text = "\n".join(b.get("text", "") for b in res.get("content", []) if isinstance(b, dict) and b.get("type") == "text")
                if res.get("isError"):
                    raise McpError(text[:300] or "tool reported an error")
                return text
            out.append(Tool(name, str(t.get("description") or name)[:1000], call, t.get("inputSchema") or {"type": "object"},
                            (risk_by_name or {}).get(name, risk), timeout))
        return out
