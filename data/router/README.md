# Router training set (phase 5)

Generated training data for the two-head router: **task** × **live-info need**.

**Train only.** Evaluation uses:
- the corpus dev/test splits (`tests/eval/corpus/`);
- the slice probes (`tests/eval/probes/`);
- the topic-change set (`tests/eval/topic_change/`);
- your real labelled chats (`source: observed`).

`devtools/train_data.py` drops any example that duplicates or near-duplicates one of those (cosine ≥ 0.92), so nothing here can inflate a score.

```bash
uv run python -m devtools.train_data      # counts by task × live, leakage report
```

## Format

```yaml
task: CODING                 # default task for plain-string items in this file
items:
  - "regex to match an indian pincode"                 # task = file default, live = none
  - {q: "latest stable version of node?", l: web}      # l: live need (web | weather)
  - {q: "...", t: GENERAL, l: web}                     # t: overrides the task
  - h: ["how do I undo my last commit?", "git reset --soft HEAD~1 keeps the changes staged."]
    q: "and if it's already pushed?"                   # h: earlier turns, user first, alternating
```

## Labelling guide

### Task (what kind of work)

| Task | Covers | Boundary decisions (match the existing corpus) |
|---|---|---|
| **CODING** | writing, reading, fixing or reviewing code; shell, git, SQL, regex, configs, CI, Docker commands; programming how-tos; error messages and stack traces | "what is docker" (a one-line concept) is GENERAL. "how do I write a Dockerfile for X" is CODING. Email *list/template* plumbing is CODING. |
| **MATH** | producing a numeric or symbolic answer: arithmetic, percentages, algebra, calculus, statistics, probability, unit conversions, word problems | Numbers alone don't make MATH: "top 10 places", "what happened in 1947" and "iPhone 16 price" are not MATH. |
| **CREATIVE** | original or stylised writing: poems, stories, jokes, lyrics, slogans, names, toasts, captions, role-play; drafting or rewriting emails, letters, essays, posts in a tone | "draft an email to my manager" is CREATIVE (corpus convention). Summarising or translating faithfully is GENERAL. |
| **REASONING** | multi-step analysis where the answer needs weighing: decisions with trade-offs, plans under constraints, logic puzzles, "think it through", "compare X vs Y for my situation" | Trivial preferences ("what should I eat tonight") are GENERAL. A technical design trade-off ("queue or cron for this job?") is REASONING unless it asks for the code. |
| **GENERAL** | everything else: explanations, facts, how-to outside code, advice, chit-chat, summaries, translations, reading a page someone linked | Default when nothing above clearly applies. |

### Live (does the answer need information from outside the model?)

| Live | When | Not live |
|---|---|---|
| **web** | the answer depends on things that change or are recent: the time and date (the clock tool is only offered with a live need), news, prices, scores and results, releases and versions, current office holders, outages and status, schedules, "latest", "this week"; an explicit "search / look up / google"; reading a URL the user gave | stable facts ("capital of Australia", "who wrote Hamlet", "how photosynthesis works"); content the user pasted |
| **weather** | weather, forecast, rain, temperature, humidity, wind, "do I need an umbrella / jacket" for a place or a day | weather as a metaphor ("a stormy meeting"); climate *science* ("why is it hotter in May") is GENERAL, none |

**Live is independent of task.** Examples:
- "who won the final?" → GENERAL + web
- "use the newest pandas feature to …" → CODING + web
- "convert today's dollar rate: 250 USD in rupees" → MATH + web
- "write a poem about tomorrow's forecast in Pune" → CREATIVE + weather
- "should I postpone the trek given this week's forecast?" → REASONING + weather

**In conversations,** label the *last* user message in the context of the earlier turns:
- "and tomorrow?" after a weather question is GENERAL + weather;
- "still failing" after a stack trace is CODING;
- a topic switch takes the new topic's labels, not the old one's.

## Topic changes (added for run D)

Runs A to C learned "after code comes code": 81 of their 90 after-coding chats stayed on coding, and replies were one short line, unlike real ones. Three files fix that:

| File | What it teaches |
|---|---|
| `topic_switch.yaml` | The same self-contained message alone and after unrelated histories, always with the same label |
| `topic_followups.yaml` | Real follow-ups after the same histories, so the history still counts when it's needed |
| `casual_short.yaml` | Short, casual, typo-ridden messages, creative and general look-alikes, and "today" or a city name without weather |

Write replies the way models write them (markdown, code blocks, about 300 characters). `tests/eval/topic_change/` is the matching test set and is report-only. Never add the same message twice: the guard drops every copy.

## Mapping to the 7 legacy routes

The eval corpus and the dashboard use 7 routes:

| Generated labels | Legacy route |
|---|---|
| GENERAL + web | SEARCH |
| GENERAL + weather | WEATHER |
| any other task + live | that task, and the live label is kept separately |

`devtools/train_data.py` does this mapping.
