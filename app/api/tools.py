"""
Tool discovery for clients (routed through the API Gateway as GET /api/v1/tools).

Lists only tools (and response modes) that are registered/enabled right now, so the UI can never offer a tool the
pipeline would reject. Authentication is enforced by the gateway (JWT); this service is not exposed
publicly and the response contains no secrets.
"""

from uuid import UUID

from fastapi import APIRouter, Header

from app.api.dependencies import ContainerDep
from app.tools.connector import ConnectorToolset
from app.tools.selection import MAX_SELECTED_TOOLS, list_enabled_tools
from app.workflow_engine.modes import available_modes

router = APIRouter(prefix="/v1", tags=["tools"])


@router.get("/tools")
async def list_tools(container: ContainerDep, x_user_id: str | None = Header(default=None)) -> dict:
    registry = container.tool_registry
    tools = list_enabled_tools(registry) if registry is not None else []
    client = getattr(container, "connector_client", None)
    if registry is not None and client is not None and container.config.enable_connectors and x_user_id:
        # The gateway forwards the authenticated user's id. Their connected-app tools are added (never cached globally).
        try:
            user_id = str(UUID(x_user_id))
        except ValueError:
            user_id = ""
        if user_id:
            extra, _ = await ConnectorToolset(client).for_user(user_id)
            with registry.request_tools(extra):
                tools = list_enabled_tools(registry)
    # `modes` are the selectable response modes; "Auto" (no mode) is implicit and is the default.
    return {"tools": tools, "max_selected": MAX_SELECTED_TOOLS, "modes": available_modes(container.config)}
