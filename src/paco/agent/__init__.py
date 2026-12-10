"""The chat's agent: the host between the model (any provider, paco.llm) and PACo's MCP server.
The model sees the server's tool cards and instructions, asks for tool calls, and reads their
results; none until the new workflow's tools come. The loop (loop.py), the tools and results as
the model reads them (conversion.py), and the record of a conversation (record.py)."""
