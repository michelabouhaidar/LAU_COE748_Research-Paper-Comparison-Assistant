"""Message inspection and event logging.

Every event is printed to the console as it happens and kept in memory so the
UI developer view can show it. API keys are redacted from everything logged.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

_SECRET_VARS = ("GOOGLE_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY")


def redact(text: str) -> str:
    """Replace any configured API key found in the text with [redacted]."""
    for var in _SECRET_VARS:
        secret = os.environ.get(var)
        if secret and len(secret) > 6:
            text = text.replace(secret, "[redacted]")
    return text


def message_text(msg: BaseMessage) -> str:
    """Return the text content of a LangChain message."""
    try:
        return msg.text if isinstance(msg.text, str) else msg.text()  # type: ignore[operator]
    except Exception:  # noqa: BLE001
        return str(msg.content)


def message_kind(msg: BaseMessage) -> str:
    """Return the message type, marking AI messages that request tool calls."""
    if isinstance(msg, AIMessage):
        return "AIMessage (tool request)" if msg.tool_calls else "AIMessage"
    return type(msg).__name__


@dataclass
class Event:
    """One logged event: a message, node update, structured output, info or error."""
    kind: str  # message | node | structured | info | error
    thread_id: str
    run_id: str
    agent: str | None
    title: str
    payload: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)


class EventLog:
    """Collects the events of a thread, printing each one to the console as it happens."""

    def __init__(self, thread_id: str = "", run_id: str = "", echo: bool = True, max_chars: int = 600):
        self.thread_id = thread_id
        self.run_id = run_id
        self.echo = echo
        self.max_chars = max_chars
        self.events: list[Event] = []

    def _emit(self, event: Event) -> None:
        self.events.append(event)
        if self.echo:
            head = f"[{event.thread_id[:8]}|{event.run_id}] {event.agent or '-':<10} {event.title}"
            body = json.dumps(event.payload, ensure_ascii=False, default=str)
            if len(body) > self.max_chars:
                body = body[: self.max_chars] + "..."
            try:
                print(redact(f"{head}  {body}"), file=sys.stdout, flush=True)
            except UnicodeEncodeError:
                print(redact(f"{head}  {body}").encode("ascii", "replace").decode(), flush=True)

    def message(self, agent: str, msg: BaseMessage) -> None:
        """Log a LangChain message with its tool calls or tool result details."""
        payload: dict[str, Any] = {"content": redact(message_text(msg))}
        if isinstance(msg, AIMessage) and msg.tool_calls:
            payload["tool_calls"] = [
                {"name": c["name"], "args": c["args"], "tool_call_id": c["id"]} for c in msg.tool_calls
            ]
        if isinstance(msg, ToolMessage):
            payload["tool_name"] = msg.name
            payload["tool_call_id"] = msg.tool_call_id
            payload["status"] = msg.status
        self._emit(Event("message", self.thread_id, self.run_id, agent, message_kind(msg), payload))

    def structured(self, agent: str, schema: str, data: Any, errors: list[str] | None = None) -> None:
        """Log a structured output and any validation errors."""
        payload = {"schema": schema, "output": data}
        if errors:
            payload["validation_errors"] = errors
        self._emit(Event("structured", self.thread_id, self.run_id, agent, f"structured output: {schema}", payload))

    def node(self, name: str, changed: dict[str, Any]) -> None:
        """Log the state fields a node wrote."""
        self._emit(Event("node", self.thread_id, self.run_id, None, f"node {name}", changed))

    def info(self, title: str, agent: str | None = None, **payload: Any) -> None:
        """Log an informational event."""
        self._emit(Event("info", self.thread_id, self.run_id, agent, title, payload))

    def error(self, title: str, agent: str | None = None, **payload: Any) -> None:
        """Log an error event."""
        self._emit(Event("error", self.thread_id, self.run_id, agent, title, payload))


def summarize_value(value: Any) -> Any:
    """Short description of a state update value for the node log."""
    if isinstance(value, dict):
        return f"dict[{len(value)}]: {', '.join(list(map(str, value))[:8])}{'...' if len(value) > 8 else ''}"
    if isinstance(value, list):
        return f"list[{len(value)}]"
    if hasattr(value, "model_dump"):
        return f"{type(value).__name__}"
    if isinstance(value, str) and len(value) > 120:
        return value[:120] + "..."
    return value


__all__ = ["EventLog", "Event", "redact", "message_text", "message_kind", "summarize_value",
           "AIMessage", "HumanMessage", "SystemMessage", "ToolMessage"]
