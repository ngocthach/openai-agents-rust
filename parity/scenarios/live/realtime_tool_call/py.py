"""Live: a text-only realtime session (WebSocket) that calls a tool and answers from its result.
Runs on the SDK's default realtime model, not on PARITY_MODEL."""

import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
import shape  # noqa: E402

from agents import function_tool  # noqa: E402
from agents.realtime import RealtimeAgent, RealtimeRunner  # noqa: E402


@function_tool
async def get_weather(city: str) -> str:
    """Get the current weather for a city"""
    return f"The weather in {city} is 17 degrees and foggy"


async def main() -> None:
    started = shape.start()
    agent = RealtimeAgent(
        name="Assistant",
        instructions="Always use the get_weather tool for weather. Answer in one short sentence.",
        tools=[get_weather],
    )
    runner = RealtimeRunner(
        agent,
        config={"model_settings": {"output_modalities": ["text"], "turn_detection": None}},
    )
    errors: list[str] = []
    calls: list[dict] = []
    outputs: list[str] = []
    counts = {"agent_start": 0, "tool_start": 0, "tool_end": 0}
    text = ""

    async def converse(session) -> None:
        nonlocal text
        await session.send_message("What is the weather in Oakland?")
        async for event in session:
            if event.type in counts:
                counts[event.type] += 1
            if event.type == "tool_start":
                calls.append({"name": event.tool.name, "arguments": json.loads(event.arguments)})
            elif event.type == "tool_end":
                outputs.append(str(event.output))
            elif event.type == "raw_model_event" and event.data.type == "output_text_delta":
                # Only the text that follows the tool's result is the answer.
                if outputs:
                    text += event.data.delta
            elif event.type == "error":
                errors.append(str(event.error)[:200])
                return
            elif event.type == "agent_end" and text:
                return

    try:
        async with await runner.run() as session:
            await asyncio.wait_for(converse(session), 60)
            history = [
                [item.type, getattr(item, "role", None), item.status if item.type == "function_call" else None]
                for item in session._history
            ]
        shape.write(
            "realtime_tool_call",
            started,
            model="default",
            errors=errors,
            tool_calls=calls,
            tool_outputs=outputs,
            event_counts=counts,
            final_output=text,
            history=history,
        )
    except Exception as e:  # noqa: BLE001
        shape.write("realtime_tool_call", started, error=e, errors=errors)


asyncio.run(main())
