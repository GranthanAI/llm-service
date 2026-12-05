"""The connector client against connector-service's published internal API (tests/contracts/connector-internal-api.json).

A small OpenAPI-subset validator (required / properties / type / enum / const / pattern / anyOf / $ref) is enough for this
contract; no extra dependency. The request bodies the client sends are validated against the contract's request schemas, and
sample responses built from the contract's response schemas are parsed by the client.
"""

import json
import re
from pathlib import Path
from typing import Any

import pytest

from app.tools.connector_client import CallConfirmation, CallOk
from tests.connectors.fake_connector import CREATE, SEARCH, USER, FakeConnectorService
from tests.connectors.harness import make_client

SPEC = json.loads((Path(__file__).parent.parent / "contracts" / "connector-internal-api.json").read_text(encoding="utf-8"))
SCHEMAS = SPEC["components"]["schemas"]
TYPES = {"string": str, "integer": int, "boolean": bool, "object": dict, "array": list, "number": (int, float)}


def validate(value: Any, schema: dict, path: str = "$") -> list[str]:
    """Errors of `value` against an OpenAPI/JSON schema (subset); empty = valid."""
    if "$ref" in schema:
        return validate(value, SCHEMAS[schema["$ref"].rsplit("/", 1)[1]], path)
    if "anyOf" in schema:
        results = [validate(value, s, path) for s in schema["anyOf"]]
        return [] if any(not r for r in results) else [f"{path}: matches none of anyOf"]
    errors: list[str] = []
    if "const" in schema and value != schema["const"]:
        errors.append(f"{path}: expected {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} not in enum")
    kind = schema.get("type")
    if kind == "null":
        return [] if value is None else [f"{path}: expected null"]
    if kind:
        ok = isinstance(value, TYPES[kind]) and not (kind == "integer" and isinstance(value, bool))
        if not ok:
            return [f"{path}: expected {kind}"]
    if kind == "string" and "pattern" in schema and not re.search(schema["pattern"], value):
        errors.append(f"{path}: does not match {schema['pattern']}")
    if kind == "object":
        props = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                errors.append(f"{path}.{name}: required")
        for name, item in value.items():
            if name in props:
                errors.extend(validate(item, props[name], f"{path}.{name}"))
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}.{name}: not allowed")
    if kind == "array":
        for i, item in enumerate(value):
            errors.extend(validate(item, schema.get("items", {}), f"{path}[{i}]"))
    return errors


def sample(schema: dict) -> Any:
    """A minimal valid instance built from a contract schema (required fields only, enum/const honoured)."""
    if "$ref" in schema:
        return sample(SCHEMAS[schema["$ref"].rsplit("/", 1)[1]])
    if "const" in schema:
        return schema["const"]
    if "enum" in schema:
        return schema["enum"][0]
    kind = schema.get("type")
    if kind == "object":
        props = schema.get("properties", {})
        return {n: sample(props[n]) for n in schema.get("required", [])}
    if kind == "array":
        return [sample(schema["items"])] if schema.get("items") else []
    return {"string": "x", "integer": 1, "boolean": False, "number": 1}.get(kind, None)


def operation(path: str) -> dict:
    return SPEC["paths"][path]["post"]


def request_schema(path: str) -> dict:
    return operation(path)["requestBody"]["content"]["application/json"]["schema"]


def response_schema(path: str) -> dict:
    return operation(path)["responses"]["200"]["content"]["application/json"]["schema"]


def test_the_contract_is_the_one_we_expect():
    assert {"/internal/v1/tools/list", "/internal/v1/tools/call"} <= set(SPEC["paths"])


async def test_list_request_body_and_response_parsing_follow_the_contract():
    fake = FakeConnectorService()
    client = make_client(fake)
    tools = await client.list_tools(USER)
    assert validate(fake.list_calls[0], request_schema("/internal/v1/tools/list")) == []
    wire = {"catalog_version": "v1", "tools": [SEARCH, CREATE]}
    assert validate(wire, response_schema("/internal/v1/tools/list")) == []        # the fake itself speaks the contract
    assert [t.name for t in tools][0] == SEARCH["name"]
    assert {t.risk for t in tools} == {"read", "write"}
    minimal = {"catalog_version": "v", "tools": [sample(SCHEMAS["ToolOut"])]}      # only the required fields
    minimal["tools"][0]["name"] = "app__tool"
    assert validate(minimal, response_schema("/internal/v1/tools/list")) == []
    fake.tools_by_user[USER] = minimal["tools"]
    client.invalidate()
    (t,) = await client.list_tools(USER)
    assert (t.user_selectable, t.when_to_use, t.user_description) == (False, "", "")      # contract defaults


@pytest.mark.parametrize("with_ids", [True, False])
async def test_call_request_body_follows_the_contract(with_ids):
    fake = FakeConnectorService()
    client = make_client(fake)
    kwargs = {"request_message_id": "m1", "conversation_id": "c1", "trace_id": "t1"} if with_ids else {}
    await client.call_tool(USER, SEARCH["name"], {"query": "q"}, **kwargs)
    body = fake.call_requests[0]
    assert validate(body, request_schema("/internal/v1/tools/call")) == []
    assert set(body) <= set(SCHEMAS["CallToolIn"]["properties"])


async def test_call_responses_built_from_the_contract_are_parsed():
    fake = FakeConnectorService()
    client = make_client(fake)
    ok = sample(SCHEMAS["CallToolOk"]) | {"app_id": "notion", "tool": SEARCH["name"], "content": "body", "truncated": True, "result_chars": 4}
    confirm = sample(SCHEMAS["CallToolConfirm"]) | {"action_id": "5b0c1f0e-1111-4222-8333-444455556666", "tool": CREATE["name"]}
    assert validate(ok, SCHEMAS["CallToolOk"]) == [] and validate(confirm, SCHEMAS["CallToolConfirm"]) == []
    fake.responses[SEARCH["name"]] = ok
    fake.responses[CREATE["name"]] = confirm
    got = await client.call_tool(USER, SEARCH["name"], {"query": "q"})
    assert got == CallOk(app_id="notion", tool=SEARCH["name"], content="body", truncated=True, result_chars=4)
    got2 = await client.call_tool(USER, CREATE["name"], {"title": "t"})
    assert isinstance(got2, CallConfirmation) and got2.action_id == confirm["action_id"] and got2.summary == confirm["summary"]


def test_every_documented_error_code_is_handled_by_the_client_texts():
    from app.tools.connector import error_text

    codes = ("NOT_CONNECTED NEEDS_REAUTH TOOL_NOT_ALLOWED INVALID_ARGS TOOL_ERROR RATE_LIMITED APP_RATE_LIMITED APP_UNAVAILABLE "
             "TIMEOUT CONNECTOR_LIMIT USER_DELETED WRITE_NOT_IN_PLAN WRITE_LIMIT_REACHED ACTION_ALREADY_PENDING INTERNAL").split()
    for code in codes:
        assert error_text(code, "short detail", "notion")
