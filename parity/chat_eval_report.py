"""Grade the `chat_eval_100` live records of both SDKs the same way and compare them.

    python3 parity/chat_eval_report.py [--out parity/out/live | --records <dir>] [--all] [--report <file.md>]

`--records parity/scenarios/live/chat_eval_100/recorded` grades the committed records of the run
described in docs/chat-eval-python-vs-rust.md, with no API call; `--all` lists every question.

A weather answer is right when the agent called `get_weather` once with the asked city and
the reply states the temperature the tool returned; a multiplication answer when it called
`multiply` once with the two numbers and the reply states the product; a fact answer when it
used no tool and the reply contains the expected keyword. The model's wording varies from run
to run, so the comparison is about these verdicts, the tool calls and the request counts.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PARITY = Path(__file__).resolve().parent
QUESTIONS = PARITY / "scenarios" / "live" / "chat_eval_100" / "questions.json"


def temperature(city: str) -> int:
    return sum(city.strip().lower().encode()) % 25 + 5


def states(text: str, number: int) -> bool:
    plain = re.sub(r"(?<=\d)[,   ](?=\d{3}\b)", "", text or "")
    return re.search(rf"(?<![\d.]){number}(?![\d])", plain) is not None


def grade(question: dict, answer: dict) -> tuple[bool, str]:
    if answer.get("error"):
        return False, "error"
    calls = answer.get("tool_calls") or []
    text = answer.get("final_output") or ""
    category = question["category"]
    if category == "weather":
        if [c.get("name") for c in calls] != ["get_weather"]:
            return False, "tool calls " + ",".join(str(c.get("name")) for c in calls)
        city = str((calls[0].get("arguments") or {}).get("city", ""))
        if city.strip().lower() != question["city"].lower():
            return False, f"city {city!r}"
        if not states(text, temperature(question["city"])):
            return False, "temperature not stated"
        return True, ""
    if category == "multiply":
        if [c.get("name") for c in calls] != ["multiply"]:
            return False, "tool calls " + ",".join(str(c.get("name")) for c in calls)
        args = calls[0].get("arguments") or {}
        if sorted([args.get("a"), args.get("b")], key=str) != sorted(
            [question["a"], question["b"]], key=str
        ):
            return False, f"arguments {args}"
        if not states(text, question["product"]):
            return False, "product not stated"
        return True, ""
    if calls:
        return False, "used a tool"
    if question["keyword"].lower() not in text.lower():
        return False, "keyword missing"
    return True, ""


def signature(answer: dict) -> str:
    return json.dumps(
        [[c.get("name"), c.get("arguments")] for c in answer.get("tool_calls") or []],
        sort_keys=True,
    )


def check_grader(questions: list[dict]) -> None:
    """Fail unless the grader rejects wrong answers and accepts a differently worded right one."""
    by_id = {q["id"]: q for q in questions}
    weather = [{"name": "get_weather", "arguments": {"city": "Tokyo"}}]
    product = by_id["m01"]["product"]
    multiply = [{"name": "multiply", "arguments": {"a": by_id["m01"]["a"], "b": by_id["m01"]["b"]}}]
    wrong = [
        ("w01", {"error": "boom"}),
        ("w01", {"tool_calls": [], "final_output": "21"}),
        ("w01", {"tool_calls": [{"name": "get_weather", "arguments": {"city": "Paris"}}], "final_output": "21"}),
        ("w01", {"tool_calls": weather, "final_output": "It is sunny and 22 C."}),
        ("w01", {"tool_calls": weather + weather, "final_output": "21"}),
        ("m01", {"tool_calls": multiply, "final_output": str(product + 1)}),
        ("m01", {"tool_calls": [], "final_output": str(product)}),
        ("f01", {"tool_calls": weather, "final_output": by_id["f01"]["keyword"]}),
        ("f01", {"tool_calls": [], "final_output": "I am not sure."}),
    ]
    for qid, answer in wrong:
        ok, _ = grade(by_id[qid], answer)
        assert not ok, f"grader accepted a wrong answer to {qid}: {answer}"
    right = {"tool_calls": multiply, "final_output": f"The product is {product:,}."}
    assert grade(by_id["m01"], right)[0], "grader rejected a right answer with a thousands separator"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(PARITY / "out" / "live"))
    parser.add_argument("--records", help="folder holding py.json and rs.json")
    parser.add_argument("--all", action="store_true", help="list every question")
    parser.add_argument("--report")
    args = parser.parse_args()
    questions = json.loads(QUESTIONS.read_text())
    check_grader(questions)
    folder = Path(args.records) if args.records else Path(args.out) / "chat_eval_100"
    records = {sdk: json.loads((folder / f"{sdk}.json").read_text()) for sdk in ("py", "rs")}
    answers = {
        sdk: {a["id"]: a for a in record.get("answers", [])} for sdk, record in records.items()
    }

    rows = []
    for q in questions:
        py, rs = answers["py"].get(q["id"], {"error": "missing"}), answers["rs"].get(
            q["id"], {"error": "missing"}
        )
        (py_ok, py_why), (rs_ok, rs_why) = grade(q, py), grade(q, rs)
        rows.append(
            {
                "q": q,
                "py": py,
                "rs": rs,
                "py_ok": py_ok,
                "rs_ok": rs_ok,
                "py_why": py_why,
                "rs_why": rs_why,
                "same_verdict": py_ok == rs_ok,
                "same_tools": signature(py) == signature(rs),
                "same_requests": py.get("requests") == rs.get("requests"),
                "same_text": (py.get("final_output") or "").strip()
                == (rs.get("final_output") or "").strip(),
            }
        )

    n = len(rows)
    lines = []
    out = lines.append
    out("# chat_eval_100: Python SDK vs Rust SDK, 100 live chats with one agent")
    out("")
    out(f"Model: `{records['py'].get('model')}`. Each question is a separate run of the same agent")
    out("(instructions, `get_weather` and `multiply` tools, `max_tokens=2000`), 8 runs at a time.")
    out(f"Wall time: Python {records['py'].get('elapsed_ms', 0) / 1000:.0f}s, "
        f"Rust {records['rs'].get('elapsed_ms', 0) / 1000:.0f}s.")
    out("")
    out("| | Python | Rust |")
    out("|---|---|---|")
    for category in ("weather", "multiply", "fact"):
        group = [r for r in rows if r["q"]["category"] == category]
        out(
            f"| {category} ({len(group)}) | {sum(r['py_ok'] for r in group)} | "
            f"{sum(r['rs_ok'] for r in group)} |"
        )
    out(f"| **correct (of {n})** | **{sum(r['py_ok'] for r in rows)}** | "
        f"**{sum(r['rs_ok'] for r in rows)}** |")
    out(f"| errors | {sum(bool(r['py'].get('error')) for r in rows)} | "
        f"{sum(bool(r['rs'].get('error')) for r in rows)} |")
    out(f"| model requests | {sum(r['py'].get('requests') or 0 for r in rows)} | "
        f"{sum(r['rs'].get('requests') or 0 for r in rows)} |")
    out("")
    out("Agreement per question:")
    out("")
    out(f"- same verdict (both right or both wrong): {sum(r['same_verdict'] for r in rows)}/{n}")
    out(f"- same tool calls (names and arguments): {sum(r['same_tools'] for r in rows)}/{n}")
    out(f"- same number of model requests: {sum(r['same_requests'] for r in rows)}/{n}")
    out(f"- identical reply text: {sum(r['same_text'] for r in rows)}/{n} "
        "(wording is not expected to repeat between runs)")
    out("")
    differing = [r for r in rows if not (r["same_verdict"] and r["same_tools"] and r["same_requests"])]
    wrong = [r for r in rows if not (r["py_ok"] and r["rs_ok"])]
    listed = rows if args.all else differing + wrong
    if listed:
        out("## Every question" if args.all else "## Questions where the SDKs differ or an answer is wrong")
        out("")
        out("| id | question | Python | Rust |")
        out("|---|---|---|---|")
        for r in {id(r): r for r in listed}.values():
            def cell(side: str) -> str:
                answer = r[side]
                verdict = "right" if r[f"{side}_ok"] else f"wrong ({r[f'{side}_why']})"
                tools = signature(answer)
                text = (answer.get("final_output") or answer.get("error") or "").replace("\n", " ")
                return f"{verdict}; tools {tools}; {answer.get('requests')} req; “{text[:90]}”".replace("|", "/")
            out(f"| {r['q']['id']} | {r['q']['question']} | {cell('py')} | {cell('rs')} |")
    report = "\n".join(lines) + "\n"
    print(report)
    if args.report:
        Path(args.report).write_text(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
