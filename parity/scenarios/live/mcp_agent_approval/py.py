"""Live: the agent's own MCP approval policy pauses a call that the server's policy would let
through; approving after a JSON round trip of the state resumes it and the tool runs once."""

import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
import shape  # noqa: E402

from agents import Agent, ModelSettings, Runner, RunState  # noqa: E402
from agents.mcp import MCPServerStdio, create_static_tool_filter  # noqa: E402

SERVER = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "tests", "fixtures", "mock_mcp_server.py"
)


async def main() -> None:
    started = shape.start()
    interruptions: list[int] = []
    asked: list[str] = []

    def ask(ctx, server, tool):
        asked.append(f"{server.name}.{tool.name}")
        return tool.name == "add"

    try:
        async with MCPServerStdio(
            name="math",
            params={"command": "python3", "args": [SERVER]},
            tool_filter=create_static_tool_filter(allowed_tool_names=["add"]),
        ) as server:
            agent = Agent(
                name="Calculator",
                instructions="Always use the add tool for sums. Reply with the number only.",
                model=os.environ["PARITY_MODEL"],
                model_settings=ModelSettings(max_tokens=2000),
                mcp_servers=[server],
                mcp_config={"tool_needs_approval": ask},
            )
            result = await Runner.run(agent, "What is 1719 + 2405?")
            interruptions.append(len(result.interruptions))
            while result.interruptions:
                state = await RunState.from_json(agent, result.to_state().to_json())
                for item in state.get_interruptions():
                    state.approve(item)
                result = await Runner.run(agent, state)
                interruptions.append(len(result.interruptions))
            outputs = [i.raw_item["output"] for i in result.new_items if i.type == "tool_call_output_item"]
            # The SDKs shape a lone text result differently (docs/parity-harness.md); the text is compared.
            texts = [o if isinstance(o, str) else "".join(p["text"] for p in o) for o in outputs]
            shape.write(
                "mcp_agent_approval",
                started,
                result,
                interruptions=interruptions,
                asked=sorted(set(asked)),
                tool_outputs=outputs,
                tool_output_texts=texts,
            )
    except Exception as e:  # noqa: BLE001
        shape.write("mcp_agent_approval", started, error=e, interruptions=interruptions)


asyncio.run(main())
