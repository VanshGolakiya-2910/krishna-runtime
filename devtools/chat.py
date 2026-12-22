"""Terminal chat through a running Krishna server — end-to-end test without Open WebUI.

    KRISHNA_PROFILE=laptop-cpu uv run uvicorn main:app --port 11435     # terminal 1
    uv run python -m devtools.chat                                       # terminal 2

Commands: /reset (clear history), /model <tag> (force a model, /model off to clear), /exit
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import httpx

DIM, RESET, BOLD = "\033[2m", "\033[0m", "\033[1m"


def chat_once(client: httpx.Client, messages: list[dict], model_override: str | None, show_thinking: bool) -> str:
    body: dict = {"model": "krishna", "messages": messages, "stream": True}
    if model_override:
        body["krishna_model"] = model_override

    reply, thinking_open = [], False
    with client.stream("POST", "/api/chat", json=body, timeout=None) as rsp:
        h = rsp.headers
        print(f"{DIM}[{h.get('x-krishna-route', '?')} · {h.get('x-krishna-band', '?')} · "
              f"conf {h.get('x-krishna-confidence', '?')} · {h.get('x-krishna-model', '?')} · "
              f"{h.get('x-krishna-method', '?')}]{RESET}")
        if rsp.status_code != 200:
            rsp.read()
            print(f"✗ HTTP {rsp.status_code}: {rsp.text[:500]}")
            return ""
        for line in rsp.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            if chunk.get("error"):
                print(f"\n✗ {chunk['error']}")
                break
            msg = chunk.get("message", {})
            if msg.get("thinking") and show_thinking:
                if not thinking_open:
                    print(DIM, end="")
                    thinking_open = True
                print(msg["thinking"], end="", flush=True)
            if msg.get("content"):
                if thinking_open:
                    print(RESET + "\n", end="")
                    thinking_open = False
                print(msg["content"], end="", flush=True)
                reply.append(msg["content"])
            if chunk.get("done"):
                secs = chunk.get("total_duration", 0) / 1e9
                toks = chunk.get("eval_count")
                rate = f" · {toks / (chunk['eval_duration'] / 1e9):.1f} tok/s" if toks and chunk.get("eval_duration") else ""
                print(f"{RESET}\n{DIM}[{secs:.1f}s{rate}]{RESET}")
    return "".join(reply)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=os.environ.get("KRISHNA_URL", "http://localhost:11435"))
    ap.add_argument("--token", default=os.environ.get("AUTH_TOKEN"), help="bearer token if AUTH_ENABLED")
    ap.add_argument("--no-thinking", action="store_true", help="hide thinking output")
    ap.add_argument("message", nargs="*", help="send one message and exit")
    args = ap.parse_args(argv)

    headers = {"Authorization": f"Bearer {args.token}"} if args.token else {}
    client = httpx.Client(base_url=args.url, headers=headers)
    try:
        client.get("/api/krishna/health", timeout=5)
    except httpx.HTTPError as e:
        print(f"✗ Krishna not reachable at {args.url}: {e}")
        return 1

    messages: list[dict] = []
    override: str | None = None

    def send(text: str) -> None:
        messages.append({"role": "user", "content": text})
        reply = chat_once(client, messages, override, not args.no_thinking)
        messages.append({"role": "assistant", "content": reply})

    if args.message:
        send(" ".join(args.message))
        return 0

    print(f"{BOLD}krishna chat{RESET} → {args.url}   (/reset, /model <tag|off>, /exit)")
    try:
        while True:
            text = input(f"\n{BOLD}you>{RESET} ").strip()
            if not text:
                continue
            if text in ("/exit", "/quit"):
                break
            if text == "/reset":
                messages.clear()
                print("history cleared")
                continue
            if text.startswith("/model"):
                arg = text.partition(" ")[2].strip()
                override = None if arg in ("", "off") else arg
                print(f"model override: {override or 'off (router decides)'}")
                continue
            send(text)
    except (EOFError, KeyboardInterrupt):
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
