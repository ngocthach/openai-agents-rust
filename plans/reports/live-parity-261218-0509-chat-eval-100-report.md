# chat_eval_100: Python SDK vs Rust SDK, 100 live chats with one agent

Model: `gpt-6-luna`. Each question is a separate run of the same agent
(instructions, `get_weather` and `multiply` tools, `max_tokens=2000`), 8 runs at a time.
Wall time: Python 35s, Rust 40s.

| | Python | Rust |
|---|---|---|
| weather (35) | 35 | 35 |
| multiply (35) | 35 | 35 |
| fact (30) | 30 | 30 |
| **correct (of 100)** | **100** | **100** |
| errors | 0 | 0 |
| model requests | 170 | 170 |

Agreement per question:

- same verdict (both right or both wrong): 100/100
- same tool calls (names and arguments): 100/100
- same number of model requests: 100/100
- identical reply text: 62/100 (wording is not expected to repeat between runs)

