from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any, Iterable


def _json_dumps_bytes(data: Any) -> bytes:
    return json.dumps(data).encode()


class FakeHTTPResponse:
    def __init__(
        self,
        *,
        status_code: int = 200,
        json_data: Any | None = None,
        content: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._json_data = json_data if json_data is not None else {}
        self.content = content if content is not None else json.dumps(self._json_data).encode()
        self.headers = headers or {"content-type": "application/json"}

    def json(self) -> Any:
        return self._json_data

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise Exception(f"HTTP {self.status_code}")


class FakeStreamResponse:
    def __init__(
        self,
        chunks: Iterable[bytes],
        *,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._chunks = list(chunks)
        self.status_code = status_code
        self.headers = headers or {"content-type": "application/x-ndjson"}

    async def aiter_bytes(self):
        for chunk in self._chunks:
            yield chunk


class FakeAsyncClient:
    def __init__(
        self,
        *,
        post_responses: list[FakeHTTPResponse] | None = None,
        stream_responses: list[FakeStreamResponse] | None = None,
        request_response: FakeHTTPResponse | None = None,
    ) -> None:
        self.post_responses = list(post_responses or [])
        self.stream_responses = list(stream_responses or [])
        self.request_response = request_response or FakeHTTPResponse()
        self.post_calls: list[dict[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []
        self.request_calls: list[dict[str, Any]] = []

    async def get(self, url: str, **kwargs):
        if not self.post_responses:
            return FakeHTTPResponse()
        return self.post_responses.pop(0)

    async def post(self, url: str, *, json: dict | None = None, headers: dict | None = None, **kwargs):
        self.post_calls.append({"url": url, "json": json, "headers": headers})
        if not self.post_responses:
            raise AssertionError("Unexpected POST call with no queued response")
        return self.post_responses.pop(0)

    @asynccontextmanager
    async def stream(self, method: str, url: str, *, json: dict | None = None, headers: dict | None = None, **kwargs):
        self.stream_calls.append(
            {"method": method, "url": url, "json": json, "headers": headers}
        )
        if self.stream_responses:
            yield self.stream_responses.pop(0)
        elif self.post_responses:
            rsp = self.post_responses.pop(0)
            data = rsp._json_data
            if "done" not in data:
                data = {**data, "done": True}
            chunk = _json_dumps_bytes(data) + b"\n"
            yield FakeStreamResponse([chunk], status_code=rsp.status_code)
        else:
            raise AssertionError("Unexpected stream call with no queued response")

    async def request(
        self,
        *,
        method: str,
        url: str,
        content: bytes | None = None,
        headers: dict[str, str] | None = None,
    ):
        self.request_calls.append(
            {"method": method, "url": url, "content": content, "headers": headers}
        )
        return self.request_response


def build_chat_body(
    text: str,
    *,
    history: list[tuple[str, Any]] | None = None,
    model: str = "client-model",
    stream: bool = False,
) -> dict[str, Any]:
    messages = [{"role": role, "content": content} for role, content in (history or [])]
    messages.append({"role": "user", "content": text})
    return {"model": model, "messages": messages, "stream": stream}


def build_generate_body(
    prompt: str,
    *,
    model: str = "client-model",
    stream: bool = False,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {"model": model, "prompt": prompt, "stream": stream}
    if extra:
        body.update(extra)
    return body


def parse_ndjson_bytes(payload: bytes) -> list[dict[str, Any]]:
    return [json.loads(line) for line in payload.decode().strip().splitlines() if line.strip()]


async def collect_streaming_body(response) -> bytes:
    parts: list[bytes] = []
    async for chunk in response.body_iterator:
        parts.append(chunk)
    return b"".join(parts)

