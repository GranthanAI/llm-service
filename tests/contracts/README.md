# Connector-service internal API contract

`connector-internal-api.json` is a verbatim copy of `connector-service-mcp/contracts/internal-api.openapi.json`
at connector-service commit `24c63ca` ("P10a: replicas flag, measured numbers in the LLD; P10 report").

llm-service tests (`tests/connectors/test_contract.py`) check the request bodies the connector client sends and the
responses it parses against this file. When connector-service changes the contract, copy the new file here, update the
commit id above, and fix the client if the test fails.
