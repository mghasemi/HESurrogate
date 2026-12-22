"""Request/response schemas for the control-plane API.

One module per domain. The schemas are the contract: they are what the OpenAPI document
shows, what the MCP server and the dashboard send, and what a validation error names. They
hold no behaviour beyond field validation — the translation into library objects lives in
:mod:`api.fhe`.
"""
