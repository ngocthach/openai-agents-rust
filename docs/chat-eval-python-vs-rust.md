# Chat eval: the Python and Rust SDKs answer 100 live chats the same way

This page records one run of the `chat_eval_100` live scenario. It ran on 2026-12-18 at commit
`b5a6c60`, against the real API with model `gpt-6-luna`. The result is that the Rust SDK behaves
like the Python SDK (`openai-agents`) on the same agent:

- **Both SDKs answered 100 of 100 questions correctly.**
- **On every question both SDKs called the same tools with the same arguments, and made the
  same number of model requests.**

The reply text matched word for word on 62 questions. The other 38 say the same thing in
different words, which also happens when one SDK runs twice.

## What was run

Each SDK ran one agent with the same setup:

- instructions: "Use the get_weather tool for weather questions and the multiply tool to
  multiply numbers; answer other questions directly without tools. Be concise.";
- two function tools, `get_weather(city)` and `multiply(a, b)`;
- `max_tokens` 2000.

Each SDK sent the agent the 100 questions in
[`questions.json`](../parity/scenarios/live/chat_eval_100/questions.json), one run per question,
8 runs at a time.

The two sides are:

- Python: [`py.py`](../parity/scenarios/live/chat_eval_100/py.py) on the Python SDK;
- Rust: the `chat_eval_100` test in [`tests/parity_live.rs`](../tests/parity_live.rs) on this
  crate.

The Rust tools declare the same JSON schemas that Python generates, so the model sees the same
request from both SDKs. The tool results are deterministic (a temperature computed from the city
name, and the real product), so every question has one right answer.

## How answers are graded

[`parity/chat_eval_report.py`](../parity/chat_eval_report.py) grades both SDKs with the same rules.

| Kind | Questions | A right answer |
|---|---|---|
| weather | 35 | calls `get_weather` exactly once, with the asked city, and states the temperature the tool returned |
| multiplication | 35 | calls `multiply` exactly once, with the two numbers in either order, and states the product (`1,517` and `1517` both count) |
| fact | 30 | calls no tool, and the reply contains the expected keyword |

Before grading anything, the script checks that the grader is strict. It feeds the grader wrong
answers and stops if any of them pass. The wrong answers cover:

- an error;
- no tool call, or a tool called twice;
- the wrong city;
- the wrong temperature or product;
- a tool called for a fact question;
- a missing keyword.

It also checks that a correct but differently formatted answer is accepted.

## Check it yourself

The raw records of this run are committed in
[`parity/scenarios/live/chat_eval_100/recorded/`](../parity/scenarios/live/chat_eval_100/recorded/).
Each answer keeps the final reply, the tool calls with their arguments, and the request count. To
grade them again with no API key:

```sh
python3 parity/chat_eval_report.py --records parity/scenarios/live/chat_eval_100/recorded --all
```

To make a fresh run against the real API, with the key in `.env`, run:

```sh
bash parity/run.sh live chat_eval_100
python3 parity/chat_eval_report.py --all
```

A fresh run sends about 170 model requests per SDK. Its wording will differ from the run on this
page, but the verdicts, tool calls and request counts are expected to match. See
[parity-harness.md](parity-harness.md) for the setup.

## Limits

- It is one run of 100 questions on one model.
- It covers a single agent with function tools. Handoffs, guardrails, sessions, streaming and
  the other features have their own capture and live scenarios in the parity harness.
- It shows that the two SDKs drive the model the same way. It does not measure how good the
  model is.

## Results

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

### Every question

| id | question | Python | Rust |
|---|---|---|---|
| w01 | What's the weather in Tokyo? | right; tools [["get_weather", {"city": "Tokyo"}]]; 2 req; “It’s sunny in Tokyo, 21°C.” | right; tools [["get_weather", {"city": "Tokyo"}]]; 2 req; “Tokyo is sunny and 21°C.” |
| w02 | How is the weather in Paris today? | right; tools [["get_weather", {"city": "Paris"}]]; 2 req; “It’s sunny in Paris today, with a temperature of 23°C.” | right; tools [["get_weather", {"city": "Paris"}]]; 2 req; “It’s sunny in Paris today, with a temperature of 23°C.” |
| w03 | Is it warm in London right now? | right; tools [["get_weather", {"city": "London"}]]; 2 req; “No—it’s sunny, but 5°C is chilly.” | right; tools [["get_weather", {"city": "London"}]]; 2 req; “No—London is sunny, but it’s 5°C, so it’s quite cold.” |
| w04 | Tell me the current temperature in Berlin. | right; tools [["get_weather", {"city": "Berlin"}]]; 2 req; “It’s 16°C in Berlin.” | right; tools [["get_weather", {"city": "Berlin"}]]; 2 req; “It’s currently 16°C in Berlin.” |
| w05 | Weather report for Madrid, please. | right; tools [["get_weather", {"city": "Madrid"}]]; 2 req; “Madrid: Sunny, 5°C.” | right; tools [["get_weather", {"city": "Madrid"}]]; 2 req; “Madrid is sunny, with a temperature of 5°C.” |
| w06 | What's the weather in Rome? | right; tools [["get_weather", {"city": "Rome"}]]; 2 req; “It’s sunny in Rome, 15°C.” | right; tools [["get_weather", {"city": "Rome"}]]; 2 req; “It’s sunny in Rome, 15°C.” |
| w07 | How is the weather in Lisbon today? | right; tools [["get_weather", {"city": "Lisbon"}]]; 2 req; “It’s sunny in Lisbon today, around 27°C.” | right; tools [["get_weather", {"city": "Lisbon"}]]; 2 req; “It’s sunny in Lisbon today, with a temperature of 27°C.” |
| w08 | Is it warm in Vienna right now? | right; tools [["get_weather", {"city": "Vienna"}]]; 2 req; “Yes—Vienna is sunny and 21°C right now, which is fairly warm.” | right; tools [["get_weather", {"city": "Vienna"}]]; 2 req; “Yes—Vienna is sunny and 21°C right now, which is fairly warm.” |
| w09 | Tell me the current temperature in Prague. | right; tools [["get_weather", {"city": "Prague"}]]; 2 req; “It’s currently 24°C in Prague.” | right; tools [["get_weather", {"city": "Prague"}]]; 2 req; “It’s currently 24°C in Prague.” |
| w10 | Weather report for Warsaw, please. | right; tools [["get_weather", {"city": "Warsaw"}]]; 2 req; “Warsaw is sunny, 16°C.” | right; tools [["get_weather", {"city": "Warsaw"}]]; 2 req; “Warsaw: sunny, 16°C.” |
| w11 | What's the weather in Oslo? | right; tools [["get_weather", {"city": "Oslo"}]]; 2 req; “It’s sunny in Oslo, 25°C.” | right; tools [["get_weather", {"city": "Oslo"}]]; 2 req; “It’s sunny in Oslo, 25°C.” |
| w12 | How is the weather in Stockholm today? | right; tools [["get_weather", {"city": "Stockholm"}]]; 2 req; “It’s sunny in Stockholm today, around 10°C.” | right; tools [["get_weather", {"city": "Stockholm"}]]; 2 req; “It’s sunny in Stockholm today, around 10°C.” |
| w13 | Is it warm in Helsinki right now? | right; tools [["get_weather", {"city": "Helsinki"}]]; 2 req; “It’s sunny in Helsinki, but at 10°C it’s probably not warm.” | right; tools [["get_weather", {"city": "Helsinki"}]]; 2 req; “No—Helsinki is sunny but only 10°C, so it’s fairly cool.” |
| w14 | Tell me the current temperature in Dublin. | right; tools [["get_weather", {"city": "Dublin"}]]; 2 req; “It’s currently 18°C in Dublin.” | right; tools [["get_weather", {"city": "Dublin"}]]; 2 req; “It’s currently 18°C in Dublin.” |
| w15 | Weather report for Athens, please. | right; tools [["get_weather", {"city": "Athens"}]]; 2 req; “Athens: sunny, 23°C.” | right; tools [["get_weather", {"city": "Athens"}]]; 2 req; “Athens is sunny and 23°C.” |
| w16 | What's the weather in Cairo? | right; tools [["get_weather", {"city": "Cairo"}]]; 2 req; “It’s sunny in Cairo, with a temperature of 6°C.” | right; tools [["get_weather", {"city": "Cairo"}]]; 2 req; “Cairo is sunny, 6°C.” |
| w17 | How is the weather in Nairobi today? | right; tools [["get_weather", {"city": "Nairobi"}]]; 2 req; “It’s sunny in Nairobi today, around 20°C.” | right; tools [["get_weather", {"city": "Nairobi"}]]; 2 req; “It’s sunny in Nairobi today, around 20°C.” |
| w18 | Is it warm in Lagos right now? | right; tools [["get_weather", {"city": "Lagos"}]]; 2 req; “No—Lagos is sunny but about 14°C right now, so it’s cool rather than warm.” | right; tools [["get_weather", {"city": "Lagos"}]]; 2 req; “It’s sunny in Lagos, but at 14°C it’s more cool than warm.” |
| w19 | Tell me the current temperature in Mumbai. | right; tools [["get_weather", {"city": "Mumbai"}]]; 2 req; “It’s currently 15°C in Mumbai.” | right; tools [["get_weather", {"city": "Mumbai"}]]; 2 req; “It’s currently 15°C in Mumbai.” |
| w20 | Weather report for Delhi, please. | right; tools [["get_weather", {"city": "Delhi"}]]; 2 req; “Delhi: Sunny, 23°C.” | right; tools [["get_weather", {"city": "Delhi"}]]; 2 req; “Delhi: Sunny, 23°C.” |
| w21 | What's the weather in Bangkok? | right; tools [["get_weather", {"city": "Bangkok"}]]; 2 req; “Bangkok is sunny, 13°C.” | right; tools [["get_weather", {"city": "Bangkok"}]]; 2 req; “It’s sunny in Bangkok, 13°C.” |
| w22 | How is the weather in Hanoi today? | right; tools [["get_weather", {"city": "Hanoi"}]]; 2 req; “It’s sunny in Hanoi today, with a temperature of 7°C.” | right; tools [["get_weather", {"city": "Hanoi"}]]; 2 req; “It’s sunny in Hanoi today, around 7°C.” |
| w23 | Is it warm in Seoul right now? | right; tools [["get_weather", {"city": "Seoul"}]]; 2 req; “No—Seoul is sunny, but it’s 7°C, so it’s cool rather than warm.” | right; tools [["get_weather", {"city": "Seoul"}]]; 2 req; “No—Seoul is sunny, but it’s 7°C, so it’s chilly.” |
| w24 | Tell me the current temperature in Beijing. | right; tools [["get_weather", {"city": "Beijing"}]]; 2 req; “It’s currently 8°C in Beijing.” | right; tools [["get_weather", {"city": "Beijing"}]]; 2 req; “It’s currently 8°C in Beijing.” |
| w25 | Weather report for Sydney, please. | right; tools [["get_weather", {"city": "Sydney"}]]; 2 req; “Sydney: Sunny, 23°C.” | right; tools [["get_weather", {"city": "Sydney"}]]; 2 req; “Sydney: sunny, 23°C.” |
| w26 | What's the weather in Toronto? | right; tools [["get_weather", {"city": "Toronto"}]]; 2 req; “It’s sunny in Toronto, with a temperature of 19°C.” | right; tools [["get_weather", {"city": "Toronto"}]]; 2 req; “It’s sunny in Toronto, 19°C.” |
| w27 | How is the weather in Chicago today? | right; tools [["get_weather", {"city": "Chicago"}]]; 2 req; “It’s sunny in Chicago today, around 23°C.” | right; tools [["get_weather", {"city": "Chicago"}]]; 2 req; “Chicago is sunny today, with a temperature of 23°C.” |
| w28 | Is it warm in Denver right now? | right; tools [["get_weather", {"city": "Denver"}]]; 2 req; “Yes—Denver is sunny and 24°C right now, which is fairly warm.” | right; tools [["get_weather", {"city": "Denver"}]]; 2 req; “Yes—Denver is sunny and 24°C (75°F), so it’s warm.” |
| w29 | Tell me the current temperature in Boston. | right; tools [["get_weather", {"city": "Boston"}]]; 2 req; “It’s currently 16°C (61°F) in Boston.” | right; tools [["get_weather", {"city": "Boston"}]]; 2 req; “It’s currently 16°C (61°F) in Boston.” |
| w30 | Weather report for Miami, please. | right; tools [["get_weather", {"city": "Miami"}]]; 2 req; “Miami is sunny, with a temperature of 5°C.” | right; tools [["get_weather", {"city": "Miami"}]]; 2 req; “Miami: sunny, 5°C.” |
| w31 | What's the weather in Lima? | right; tools [["get_weather", {"city": "Lima"}]]; 2 req; “It’s sunny in Lima, 24°C.” | right; tools [["get_weather", {"city": "Lima"}]]; 2 req; “It’s sunny in Lima, 24°C.” |
| w32 | How is the weather in Bogota today? | right; tools [["get_weather", {"city": "Bogota"}]]; 2 req; “Bogotá is sunny today, around 16°C.” | right; tools [["get_weather", {"city": "Bogota"}]]; 2 req; “It’s sunny in Bogotá today, around 16°C.” |
| w33 | Is it warm in Santiago right now? | right; tools [["get_weather", {"city": "Santiago"}]]; 2 req; “No—it's sunny but cool in Santiago right now, around 9°C.” | right; tools [["get_weather", {"city": "Santiago"}]]; 2 req; “No—it's sunny but cool in Santiago right now, around 9°C (48°F).” |
| w34 | Tell me the current temperature in Havana. | right; tools [["get_weather", {"city": "Havana"}]]; 2 req; “It’s currently 28°C in Havana.” | right; tools [["get_weather", {"city": "Havana"}]]; 2 req; “It’s currently 28°C in Havana.” |
| w35 | Weather report for Reykjavik, please. | right; tools [["get_weather", {"city": "Reykjavik"}]]; 2 req; “Reykjavik is sunny and 6°C.” | right; tools [["get_weather", {"city": "Reykjavik"}]]; 2 req; “Reykjavik is sunny, 6°C.” |
| m01 | What is 37 times 41? | right; tools [["multiply", {"a": 37, "b": 41}]]; 2 req; “37 × 41 = 1,517.” | right; tools [["multiply", {"a": 37, "b": 41}]]; 2 req; “37 × 41 = 1517.” |
| m02 | Multiply 12 by 13. | right; tools [["multiply", {"a": 12, "b": 13}]]; 2 req; “156” | right; tools [["multiply", {"a": 12, "b": 13}]]; 2 req; “156” |
| m03 | Compute 125 x 8. | right; tools [["multiply", {"a": 125, "b": 8}]]; 2 req; “125 × 8 = **1,000**.” | right; tools [["multiply", {"a": 125, "b": 8}]]; 2 req; “1000” |
| m04 | How much is 99 multiplied by 99? | right; tools [["multiply", {"a": 99, "b": 99}]]; 2 req; “99 × 99 = 9801.” | right; tools [["multiply", {"a": 99, "b": 99}]]; 2 req; “99 × 99 = 9,801.” |
| m05 | What do you get when you multiply 64 and 27? | right; tools [["multiply", {"a": 64, "b": 27}]]; 2 req; “64 × 27 = 1,728.” | right; tools [["multiply", {"a": 64, "b": 27}]]; 2 req; “64 × 27 = 1,728.” |
| m06 | What is 318 times 7? | right; tools [["multiply", {"a": 318, "b": 7}]]; 2 req; “318 × 7 = 2,226.” | right; tools [["multiply", {"a": 318, "b": 7}]]; 2 req; “318 × 7 = 2,226.” |
| m07 | Multiply 45 by 45. | right; tools [["multiply", {"a": 45, "b": 45}]]; 2 req; “45 × 45 = 2025.” | right; tools [["multiply", {"a": 45, "b": 45}]]; 2 req; “45 × 45 = 2,025.” |
| m08 | Compute 250 x 16. | right; tools [["multiply", {"a": 250, "b": 16}]]; 2 req; “250 × 16 = 4,000.” | right; tools [["multiply", {"a": 250, "b": 16}]]; 2 req; “250 × 16 = 4,000” |
| m09 | How much is 73 multiplied by 19? | right; tools [["multiply", {"a": 73, "b": 19}]]; 2 req; “73 × 19 = 1,387.” | right; tools [["multiply", {"a": 73, "b": 19}]]; 2 req; “73 × 19 = **1,387**.” |
| m10 | What do you get when you multiply 88 and 11? | right; tools [["multiply", {"a": 88, "b": 11}]]; 2 req; “968” | right; tools [["multiply", {"a": 88, "b": 11}]]; 2 req; “968” |
| m11 | What is 456 times 3? | right; tools [["multiply", {"a": 456, "b": 3}]]; 2 req; “456 × 3 = 1,368.” | right; tools [["multiply", {"a": 456, "b": 3}]]; 2 req; “456 × 3 = 1,368.” |
| m12 | Multiply 21 by 34. | right; tools [["multiply", {"a": 21, "b": 34}]]; 2 req; “21 × 34 = 714.” | right; tools [["multiply", {"a": 21, "b": 34}]]; 2 req; “21 × 34 = 714.” |
| m13 | Compute 17 x 23. | right; tools [["multiply", {"a": 17, "b": 23}]]; 2 req; “17 × 23 = 391.” | right; tools [["multiply", {"a": 17, "b": 23}]]; 2 req; “17 × 23 = 391.” |
| m14 | How much is 144 multiplied by 12? | right; tools [["multiply", {"a": 144, "b": 12}]]; 2 req; “144 × 12 = 1,728.” | right; tools [["multiply", {"a": 144, "b": 12}]]; 2 req; “144 × 12 = 1,728.” |
| m15 | What do you get when you multiply 303 and 9? | right; tools [["multiply", {"a": 303, "b": 9}]]; 2 req; “303 × 9 = 2727.” | right; tools [["multiply", {"a": 303, "b": 9}]]; 2 req; “303 × 9 = 2,727.” |
| m16 | What is 55 times 66? | right; tools [["multiply", {"a": 55, "b": 66}]]; 2 req; “55 × 66 = 3,630.” | right; tools [["multiply", {"a": 55, "b": 66}]]; 2 req; “55 × 66 = **3,630**.” |
| m17 | Multiply 81 by 79. | right; tools [["multiply", {"a": 81, "b": 79}]]; 2 req; “81 × 79 = 6,399.” | right; tools [["multiply", {"a": 81, "b": 79}]]; 2 req; “81 × 79 = 6,399.” |
| m18 | Compute 222 x 5. | right; tools [["multiply", {"a": 222, "b": 5}]]; 2 req; “1110” | right; tools [["multiply", {"a": 222, "b": 5}]]; 2 req; “1110” |
| m19 | How much is 36 multiplied by 48? | right; tools [["multiply", {"a": 36, "b": 48}]]; 2 req; “36 × 48 = 1,728.” | right; tools [["multiply", {"a": 36, "b": 48}]]; 2 req; “36 × 48 = 1,728.” |
| m20 | What do you get when you multiply 19 and 19? | right; tools [["multiply", {"a": 19, "b": 19}]]; 2 req; “361” | right; tools [["multiply", {"a": 19, "b": 19}]]; 2 req; “361” |
| m21 | What is 512 times 4? | right; tools [["multiply", {"a": 512, "b": 4}]]; 2 req; “512 × 4 = 2,048.” | right; tools [["multiply", {"a": 512, "b": 4}]]; 2 req; “512 × 4 = 2,048.” |
| m22 | Multiply 67 by 89. | right; tools [["multiply", {"a": 67, "b": 89}]]; 2 req; “67 × 89 = 5,963.” | right; tools [["multiply", {"a": 67, "b": 89}]]; 2 req; “67 × 89 = 5,963.” |
| m23 | Compute 14 x 15. | right; tools [["multiply", {"a": 14, "b": 15}]]; 2 req; “210” | right; tools [["multiply", {"a": 14, "b": 15}]]; 2 req; “14 × 15 = 210.” |
| m24 | How much is 707 multiplied by 6? | right; tools [["multiply", {"a": 707, "b": 6}]]; 2 req; “707 × 6 = **4,242**.” | right; tools [["multiply", {"a": 707, "b": 6}]]; 2 req; “707 × 6 = 4,242.” |
| m25 | What do you get when you multiply 28 and 31? | right; tools [["multiply", {"a": 28, "b": 31}]]; 2 req; “868” | right; tools [["multiply", {"a": 28, "b": 31}]]; 2 req; “28 × 31 = 868.” |
| m26 | What is 93 times 47? | right; tools [["multiply", {"a": 93, "b": 47}]]; 2 req; “93 × 47 = **4,371**.” | right; tools [["multiply", {"a": 93, "b": 47}]]; 2 req; “93 × 47 = 4,371.” |
| m27 | Multiply 160 by 25. | right; tools [["multiply", {"a": 160, "b": 25}]]; 2 req; “160 × 25 = 4,000.” | right; tools [["multiply", {"a": 160, "b": 25}]]; 2 req; “160 × 25 = 4,000.” |
| m28 | Compute 11 x 111. | right; tools [["multiply", {"a": 11, "b": 111}]]; 2 req; “1221” | right; tools [["multiply", {"a": 11, "b": 111}]]; 2 req; “11 × 111 = 1221.” |
| m29 | How much is 42 multiplied by 58? | right; tools [["multiply", {"a": 42, "b": 58}]]; 2 req; “42 × 58 = 2,436.” | right; tools [["multiply", {"a": 42, "b": 58}]]; 2 req; “42 × 58 = **2,436**.” |
| m30 | What do you get when you multiply 76 and 54? | right; tools [["multiply", {"a": 76, "b": 54}]]; 2 req; “76 × 54 = 4,104.” | right; tools [["multiply", {"a": 76, "b": 54}]]; 2 req; “4104” |
| m31 | What is 39 times 61? | right; tools [["multiply", {"a": 39, "b": 61}]]; 2 req; “39 × 61 = 2,379.” | right; tools [["multiply", {"a": 39, "b": 61}]]; 2 req; “39 × 61 = 2,379.” |
| m32 | Multiply 84 by 26. | right; tools [["multiply", {"a": 84, "b": 26}]]; 2 req; “84 × 26 = 2,184.” | right; tools [["multiply", {"a": 84, "b": 26}]]; 2 req; “84 × 26 = 2,184.” |
| m33 | Compute 123 x 9. | right; tools [["multiply", {"a": 123, "b": 9}]]; 2 req; “123 × 9 = 1107.” | right; tools [["multiply", {"a": 123, "b": 9}]]; 2 req; “123 × 9 = 1107.” |
| m34 | How much is 57 multiplied by 77? | right; tools [["multiply", {"a": 57, "b": 77}]]; 2 req; “57 × 77 = 4,389.” | right; tools [["multiply", {"a": 57, "b": 77}]]; 2 req; “57 × 77 = 4,389.” |
| m35 | What do you get when you multiply 96 and 104? | right; tools [["multiply", {"a": 96, "b": 104}]]; 2 req; “96 × 104 = 9,984.” | right; tools [["multiply", {"a": 96, "b": 104}]]; 2 req; “9984” |
| f01 | What is the capital of France? Answer in one word. | right; tools []; 1 req; “Paris” | right; tools []; 1 req; “Paris” |
| f02 | What is the capital of Japan? Answer in one word. | right; tools []; 1 req; “Tokyo” | right; tools []; 1 req; “Tokyo” |
| f03 | What is the capital of Italy? Answer in one word. | right; tools []; 1 req; “Rome” | right; tools []; 1 req; “Rome” |
| f04 | What is the capital of Vietnam? Answer in one word. | right; tools []; 1 req; “Hanoi” | right; tools []; 1 req; “Hanoi” |
| f05 | What is the capital of Canada? Answer in one word. | right; tools []; 1 req; “Ottawa” | right; tools []; 1 req; “Ottawa” |
| f06 | What is the capital of Australia? Answer in one word. | right; tools []; 1 req; “Canberra” | right; tools []; 1 req; “Canberra” |
| f07 | Which planet is known as the Red Planet? Answer in one word. | right; tools []; 1 req; “Mars” | right; tools []; 1 req; “Mars” |
| f08 | What is the largest planet in our solar system? Answer in one word. | right; tools []; 1 req; “Jupiter” | right; tools []; 1 req; “Jupiter” |
| f09 | What gas do plants absorb from the air for photosynthesis? Give the common name. | right; tools []; 1 req; “Carbon dioxide.” | right; tools []; 1 req; “Carbon dioxide.” |
| f10 | What is the chemical symbol for gold? | right; tools []; 1 req; “Au” | right; tools []; 1 req; “Au” |
| f11 | What is the chemical symbol for sodium? | right; tools []; 1 req; “Na” | right; tools []; 1 req; “Na” |
| f12 | How many continents are there? Answer with a number. | right; tools []; 1 req; “7” | right; tools []; 1 req; “7” |
| f13 | How many days are in a leap year? Answer with a number. | right; tools []; 1 req; “366” | right; tools []; 1 req; “366” |
| f14 | How many sides does a hexagon have? Answer with a number. | right; tools []; 1 req; “6” | right; tools []; 1 req; “6” |
| f15 | What is the boiling point of water at sea level in Celsius? Answer with a number. | right; tools []; 1 req; “100” | right; tools []; 1 req; “100” |
| f16 | Who wrote 'Romeo and Juliet'? Give the surname. | right; tools []; 1 req; “Shakespeare” | right; tools []; 1 req; “Shakespeare” |
| f17 | Who painted the Mona Lisa? Give the full name. | right; tools []; 1 req; “Leonardo da Vinci.” | right; tools []; 1 req; “Leonardo da Vinci.” |
| f18 | Which ocean is the largest? Answer in one word. | right; tools []; 1 req; “Pacific” | right; tools []; 1 req; “Pacific” |
| f19 | What is the longest river in Africa? Answer in one word. | right; tools []; 1 req; “Nile” | right; tools []; 1 req; “Nile” |
| f20 | What is the tallest mountain on Earth? Answer with its name. | right; tools []; 1 req; “Mount Everest” | right; tools []; 1 req; “Mount Everest” |
| f21 | What is the square root of 81? Answer with a number. | right; tools []; 1 req; “9” | right; tools []; 1 req; “9” |
| f22 | What is the freezing point of water in Fahrenheit? Answer with a number. | right; tools []; 1 req; “32” | right; tools []; 1 req; “32” |
| f23 | Which programming language is the Rust compiler mostly written in? Answer in one word. | right; tools []; 1 req; “Rust” | right; tools []; 1 req; “Rust” |
| f24 | What does CPU stand for? | right; tools []; 1 req; “CPU stands for **Central Processing Unit**.” | right; tools []; 1 req; “CPU stands for **central processing unit**.” |
| f25 | What does HTML stand for? | right; tools []; 1 req; “HTML stands for **HyperText Markup Language**.” | right; tools []; 1 req; “HTML stands for **HyperText Markup Language**.” |
| f26 | What is the opposite of 'cold'? Answer in one word. | right; tools []; 1 req; “Hot” | right; tools []; 1 req; “Hot” |
| f27 | Translate 'thank you' into Spanish. | right; tools []; 1 req; “Gracias.” | right; tools []; 1 req; “Gracias.” |
| f28 | Translate 'hello' into French. | right; tools []; 1 req; “Bonjour.” | right; tools []; 1 req; “Bonjour.” |
| f29 | What color do you get by mixing blue and yellow? Answer in one word. | right; tools []; 1 req; “Green” | right; tools []; 1 req; “Green” |
| f30 | How many minutes are in an hour? Answer with a number. | right; tools []; 1 req; “60” | right; tools []; 1 req; “60” |
