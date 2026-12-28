"""The JSON-RPC codes our MCP servers refuse a call with."""

# The user's role may not call the tool.
FORBIDDEN_CODE = -32003
# The tool's own rules refuse the call: there is no such card, the limit is already set.
REFUSED_CODE = -32002
