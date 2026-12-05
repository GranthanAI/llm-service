"""A fake connector-service (internal API v1) served in-process through an ASGI transport: no network, no real service."""

from collections.abc import Callable
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

USER = "11111111-1111-4111-8111-111111111111"
OTHER_USER = "22222222-2222-4222-8222-222222222222"


def tool(name: str, app_id: str = "notion", risk: str = "read", required: str | None = "query", selectable: bool = True, **extra: Any) -> dict:
    props = {required: {"type": "string"}} if required else {}
    return {
        "name": name, "app_id": app_id, "description": f"{name} description", "risk": risk,
        "parameters": {"type": "object", "properties": props, "required": [required] if required else []},
        "when_to_use": f"use {name} when asked about {app_id}", "when_not_to_use": "not for general knowledge",
        "user_description": f"{name} for users", "user_selectable": selectable, **extra,
    }


SEARCH = tool("notion__notion-search")
FETCH = tool("notion__notion-fetch", required="id")
CREATE = tool("notion__notion-create-pages", risk="write", required="title", selectable=False)
UPDATE = tool("notion__notion-update-page", risk="write", required="title", selectable=False)


class FakeConnectorService:
    def __init__(self, tools_by_user: dict[str, list[dict]] | None = None):
        self.tools_by_user = tools_by_user if tools_by_user is not None else {USER: [SEARCH, FETCH, CREATE, UPDATE]}
        self.list_calls: list[dict] = []
        self.call_requests: list[dict] = []
        self.headers: list[str | None] = []
        self.list_delay: Callable[[], None] | None = None
        # tool name -> JSON body (status 200) or (status, problem body, headers)
        self.responses: dict[str, Any] = {}
        self.app = FastAPI()

        @self.app.post("/internal/v1/tools/list")
        async def list_tools(request: Request):
            body = await request.json()
            self.headers.append(request.headers.get("authorization"))
            self.list_calls.append(body)
            return {"catalog_version": "v1", "tools": self.tools_by_user.get(body["user_id"], [])}

        @self.app.post("/internal/v1/tools/call")
        async def call_tool(request: Request):
            body = await request.json()
            self.call_requests.append(body)
            reply = self.responses.get(body["tool"])
            if reply is None:
                return {"status": "ok", "app_id": body["tool"].split("__")[0], "tool": body["tool"], "content": f"result of {body['tool']}",
                        "truncated": False, "result_chars": 20}
            if isinstance(reply, tuple):
                status, problem, headers = reply
                return JSONResponse(problem, status_code=status, media_type="application/problem+json", headers=headers)
            return reply

    def transport(self) -> httpx.ASGITransport:
        return httpx.ASGITransport(app=self.app)

    def ok(self, tool_name: str, content: str, truncated: bool = False) -> None:
        self.responses[tool_name] = {"status": "ok", "app_id": tool_name.split("__")[0], "tool": tool_name, "content": content,
                                     "truncated": truncated, "result_chars": len(content)}

    def confirm(self, tool_name: str, action_id: str, summary: str = "Create the page 'Plan'") -> None:
        self.responses[tool_name] = {"status": "confirmation_required", "action_id": action_id, "app_id": tool_name.split("__")[0],
                                     "tool": tool_name, "summary": summary, "expires_at": "2030-01-01T00:00:00Z"}

    def problem(self, tool_name: str, code: str, status: int = 409, detail: str = "", headers: dict | None = None) -> None:
        self.responses[tool_name] = (status, {"type": "about:blank", "title": code, "status": status, "code": code, "detail": detail}, headers or {})
