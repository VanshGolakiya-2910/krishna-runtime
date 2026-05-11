from pipeline.traceback import _build_summary, _parse_js, _parse_python, enrich_coding_context


PY_TRACEBACK = """Traceback (most recent call last):
  File "/app/main.py", line 42, in handler
    explode()
ValueError: invalid token
"""


JS_TRACEBACK = """TypeError: Cannot read properties of undefined (reading 'id')
    at renderCard (/src/ui.js:10:5)
    at async bootstrap (/src/index.js:4:1)
"""


PY_MULTI_TRACEBACK = """Traceback (most recent call last):
  File "/app/main.py", line 10, in main
    handler()
  File "/app/worker.py", line 52, in handler
    explode()
RuntimeError: boom
"""


def test_parse_python_traceback_extracts_last_frame():
    parsed = _parse_python(PY_TRACEBACK)

    assert parsed == {
        "type": "ValueError",
        "message": "invalid token",
        "file": "/app/main.py",
        "line": 42,
        "function": "handler",
        "frames": 1,
    }


def test_parse_js_traceback_extracts_summary():
    parsed = _parse_js(JS_TRACEBACK)

    assert parsed["type"] == "TypeError"
    assert parsed["frames"] == 2
    assert "renderCard" in parsed["top_frame"]


def test_parse_python_traceback_uses_last_frame_when_multiple_exist():
    parsed = _parse_python(PY_MULTI_TRACEBACK)

    assert parsed["file"] == "/app/worker.py"
    assert parsed["line"] == 52
    assert parsed["function"] == "handler"
    assert parsed["frames"] == 2


def test_parse_python_traceback_returns_none_without_frames():
    assert _parse_python("ValueError: nope") is None


def test_parse_js_traceback_returns_summary_even_without_frames():
    parsed = _parse_js("TypeError: nope")

    assert parsed["type"] == "TypeError"
    assert parsed["frames"] == 0
    assert parsed["top_frame"] is None


def test_build_summary_formats_python_error():
    summary = _build_summary(_parse_python(PY_TRACEBACK), "Python")

    assert "[Python Error Summary]" in summary
    assert "ValueError" in summary
    assert "/app/main.py:42" in summary


def test_enrich_coding_context_appends_to_existing_system_message():
    body = {
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": PY_TRACEBACK},
        ]
    }

    enriched = enrich_coding_context(body)

    assert enriched["messages"][0]["role"] == "system"
    assert "You are helpful." in enriched["messages"][0]["content"]
    assert "[Python Error Summary]" in enriched["messages"][0]["content"]


def test_enrich_coding_context_inserts_new_system_message_when_missing():
    body = {"messages": [{"role": "user", "content": JS_TRACEBACK}]}

    enriched = enrich_coding_context(body)

    assert enriched["messages"][0]["role"] == "system"
    assert "[JavaScript Error Summary]" in enriched["messages"][0]["content"]


def test_enrich_coding_context_keeps_existing_system_instructions_and_appends_summary():
    body = {
        "messages": [
            {"role": "system", "content": "You are a coding assistant.\nUse bullet points."},
            {"role": "user", "content": PY_MULTI_TRACEBACK},
        ]
    }

    enriched = enrich_coding_context(body)

    assert "You are a coding assistant." in enriched["messages"][0]["content"]
    assert "[Python Error Summary]" in enriched["messages"][0]["content"]
    assert "RuntimeError" in enriched["messages"][0]["content"]


def test_enrich_coding_context_is_not_idempotent_today_and_duplicates_summary():
    body = {"messages": [{"role": "user", "content": PY_TRACEBACK}]}

    once = enrich_coding_context(body)
    twice = enrich_coding_context(once)

    assert twice["messages"][0]["content"].count("[Python Error Summary]") == 2


def test_enrich_coding_context_noops_without_traceback():
    body = {"messages": [{"role": "user", "content": "can you refactor this login flow"}]}

    enriched = enrich_coding_context(body)

    assert enriched == body


def test_enrich_coding_context_ignores_non_string_content():
    body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "not a traceback"}]}]}

    enriched = enrich_coding_context(body)

    assert enriched == body
