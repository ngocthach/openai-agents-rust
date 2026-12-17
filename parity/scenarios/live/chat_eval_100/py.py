"""Live eval: 100 independent chats with one tool-using agent (see questions.json).

Each chat is its own run. The record keeps, per question, the tool calls, the final output, the
request count and any error; `parity/chat_eval_report.py` grades both SDKs the same way.
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Annotated

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
import shape  # noqa: E402

from agents import Agent, ModelSettings, Runner  # noqa: E402
from agents.decorators import tool  # noqa: E402

INSTRUCTIONS = (
    "You are a helpful assistant. Use the get_weather tool for weather questions and the "
    "multiply tool to multiply numbers; answer other questions directly without tools. "
    "Be concise."
)
CONCURRENCY = 8


def temperature(city: str) -> int:
    return sum(city.strip().lower().encode()) % 25 + 5


@tool
def get_weather(city: Annotated[str, "The city to get the weather for"]) -> str:
    """Get the current weather for a city."""
    return f"{city}: sunny, {temperature(city)} C"


@tool
def multiply(
    a: Annotated[int, "The first number"], b: Annotated[int, "The second number"]
) -> str:
    """Multiply two integers."""
    return str(a * b)


async def main() -> None:
    started = shape.start()
    questions = json.loads((Path(__file__).parent / "questions.json").read_text())
    agent = Agent(
        name="Assistant",
        instructions=INSTRUCTIONS,
        model=os.environ["PARITY_MODEL"],
        model_settings=ModelSettings(max_tokens=2000),
        tools=[get_weather, multiply],
    )
    gate = asyncio.Semaphore(CONCURRENCY)

    async def ask(question: dict) -> dict:
        async with gate:
            answer = {"id": question["id"], "error": None}
            try:
                result = await Runner.run(agent, question["question"])
            except Exception as e:  # noqa: BLE001
                answer["error"] = f"{type(e).__name__}: {str(e)[:160]}"
                return answer
            run = shape.from_result(result)
            answer.update(
                final_output=run["final_output"],
                tool_calls=run["tool_calls"],
                requests=run["usage"]["requests"],
            )
            return answer

    answers = await asyncio.gather(*(ask(q) for q in questions))
    shape.write("chat_eval_100", started, answers=answers)


asyncio.run(main())
