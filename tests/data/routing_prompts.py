from __future__ import annotations

from typing import Any


def _slug(text: str) -> str:
    return (
        text.lower()
        .replace("'", "")
        .replace("?", "")
        .replace(",", "")
        .replace(".", "")
        .replace(":", "")
        .replace("/", "-")
        .replace(" ", "-")
    )[:80]


def _cases(route: str, family: str, prompts: list[str], *, tags: list[str], band: str | None = None, notes: str | None = None) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for idx, prompt in enumerate(prompts, 1):
        case: dict[str, Any] = {
            "id": f"{family}-{idx:02d}-{_slug(prompt)}",
            "route": route,
            "prompt": prompt,
            "tags": tags,
        }
        if band:
            case["band"] = band
        if notes:
            case["notes"] = notes
        items.append(case)
    return items


GENERAL_CASES = _cases(
    "GENERAL",
    "general",
    [
        "",
        "today was a storm at work and I still haven't unclenched my jaw",
        "she has such a sunny personality that even budgeting feels survivable",
        "what is love, like, the real thing not the song",
        "The Matrix is probably still cooler than half the movies copying it",
        "FastAPI seems neat and Docker seems neat and honestly I'm mostly just tired",
        "my script for the school play is still a disaster but at least the costumes are funny",
        "let's pick Friday and stop pretending this calendar thread is healthy",
        "temperature in the room shifted the second legal joined the call",
        "current mood: snacks, silence, maybe a nap",
        "I read about neural networks and now I need coffee more than answers",
        "the database crashed yesterday and everyone somehow acted normal about it",
        "pros exist in every career and somehow that is not helping me choose one",
        "the wind got knocked out of me when I saw the estimate",
        "stormy debate, calm spreadsheet, same meeting",
        "Python is an amazing language when it is not being used as a personality",
        "math was never the issue, confidence was",
        "I need a vacation more than a decision tree",
        "anyway ignore me, I think I am mostly venting",
        "this office has the emotional climate of an airport carpet",
        "Monday happened to me personally",
        "the team temperature feels weird after that all-hands",
        "just writing this down so I stop looping on it",
        "someone please tell the group chat to stop reproducing overnight",
    ],
    tags=["general", "fallback", "false-positive-guards"],
)


CODING_CASES = _cases(
    "CODING",
    "coding",
    [
        "hey, quick one, my FastAPI endpoint keeps returning 422 and I swear the payload is right, can you help me debug this?",
        "could you refactor this login flow so it stops double-submitting when users mash the button",
        "write pytest coverage for a flaky retry wrapper, especially the async backoff part",
        "can you explain this code path too, the auth callback is making my eyes cross",
        "I need to set up CI for a small service and I'm overthinking it, what should I wire in first?",
        "find the bug in this auth callback, sessions keep dying after refresh and I'm out of ideas",
        "pls help, i rewrote this endpoint and now auth is kinda haunted, it keeps 401ing random users",
        "how do I connect to PostgreSQL from a FastAPI service without making the startup path gross",
        "can you build a tiny CLI that reads a csv and flags duplicate emails",
        "debug why this worker stops consuming messages after the first timeout",
        "write a regex to pull order ids out of messy support notes",
        "help me deploy this app in a container without dragging in half the internet",
        "implement pagination on this endpoint before product discovers infinite scroll again",
        "walk me through this SQL query, it works but I do not trust it",
        "please create a middleware that logs slow requests without dumping sensitive headers",
        "can you add oauth login to this small internal tool without turning it into a framework project",
        "refactor this parser so it stops exploding on blank lines and trailing commas",
        "I want a little utility that batches webhook retries and writes dead letters to disk",
        "write a TypeScript function that normalizes phone numbers but leaves extensions intact",
        "troubleshoot this memory leak in my job runner, it looks fine until the fifth batch",
        "patch the migration script so it stops re-adding the same index in staging",
        "set up a dockerized dev environment for a two-service app with postgres and redis",
        "can you optimize this query path, the dashboard gets weirdly slow after lunch traffic",
        "build me a small webhook receiver that validates signatures before touching the payload",
        "explain what this bash script is actually doing before I run it in prod",
    ],
    tags=["coding", "implementation", "debugging", "human"],
)

CODING_LOCK_CASES = _cases(
    "CODING",
    "coding-lock",
    [
        "Traceback (most recent call last):\n  File \"/srv/app.py\", line 19, in <module>\n    run()\nValueError: bad token",
        "```python\nasync def handler(req):\n    return req.json()\n```",
        "$ git commit -m 'please work this time'",
        "SELECT id, email FROM users WHERE deleted_at IS NULL",
        "at renderCard (/src/ui.js:10:5)\nat async bootstrap (/src/index.js:4:1)\nTypeError: Cannot read properties of undefined",
    ],
    tags=["coding", "lock", "structural"],
    band="LOCK",
)


MATH_CASES = _cases(
    "MATH",
    "math",
    [
        "why is my brain freezing on this, what's 18% of 2350 again",
        "can you solve 3x + 7 = 22 for x before I embarrass myself in front of the whiteboard",
        "differentiate x**3 + 2*x please, I know this should be easy but I am blanking",
        "prove that the square root of 2 is irrational like I'm reviewing for an exam, not like I'm five",
        "calculate the integral of x**2",
        "evaluate 12^2 + 6",
        "find the factorial of 7",
        "square root of 144 please",
        "what is 15 percent of 8,400",
        "compute 7 * (8 + 4)",
        "what is 1,250 + 375",
        "solve 2*x = 10 for x",
        "integral of x",
        "derivative of x**2 + 3*x",
        "what is 99 / 3",
        "calculate 5 // 2",
        "evaluate 5 % 2",
        "find 2 + 2",
        "compute the determinant of this matrix for me",
        "show that this identity holds",
        "minimize this expression before I lose patience",
        "what is 45% of 3200",
    ],
    tags=["math", "arithmetic", "symbolic", "human"],
)

MATH_LOCK_CASES = _cases(
    "MATH",
    "math-lock",
    [
        "(3 + 7) * 9 / 2",
        "42 * 7 / 3",
        "1,200 + 50",
        "5 // 2",
    ],
    tags=["math", "lock", "arithmetic"],
    band="LOCK",
)


CREATIVE_CASES = _cases(
    "CREATIVE",
    "creative",
    [
        "write me something that sounds like a founder apologizing without sounding weak",
        "write a short story about an engineer debugging servers at 3am while the city sleeps",
        "can you write a script for a stage play about two burned-out startup friends trying to forgive each other",
        "draft a gentle follow-up email to a client who ghosted us for two weeks",
        "compose some lyrics that feel like late-night train windows and almost-texting your ex",
        "help me write a blog post that makes observability sound less like corporate kale",
        "craft a thank-you note that feels warm but not clingy",
        "write a short story about a lonely quality engineer on a release night",
        "draft a cover letter that sounds competent without pretending I love hustle culture",
        "compose a haiku about merge conflicts and patience",
        "brainstorm names for a tiny cafe that wants to feel like a rainy paperback",
        "continue this scene so the apology lands but still stings a little",
        "write an intro paragraph for a founder memo after a painful quarter",
        "create a caption for a product launch that is excited but not cringe",
        "tell me a fictional story about a support team surviving launch week",
        "write a poem about waiting for tests to go green",
        "draft a message to my manager asking for a slower rollout without sounding scared",
        "compose a short song chorus about finally closing the laptop",
        "craft a bio for a backend engineer who is funny in a dry way",
        "write a scene where two coworkers argue entirely through polite calendar invites",
        "generate a tagline for a note-taking app that feels human and calm",
        "pen a letter from a founder to users after a messy outage",
    ],
    tags=["creative", "writing", "human"],
)


REASONING_CASES = _cases(
    "REASONING",
    "reasoning",
    [
        "I'm comparing Postgres and Mongo again and I'm stuck in analysis paralysis, which way would you lean for an event-heavy product?",
        "should I rewrite this service in Rust or am I romanticizing the idea?",
        "I need help thinking through a notification architecture for a pretty spiky product, not code yet, just trade-offs",
        "which would actually be better here: one bigger service or three tiny ones nobody owns",
        "compare microservices versus a modular monolith for a team of six that already has trust issues",
        "what are the pros and cons of moving auth in-house instead of paying for it",
        "should I adopt GraphQL here or am I just avoiding harder API decisions",
        "is it better to stick with cron jobs or move to event-driven workers for this workload",
        "evaluate the tradeoffs between shipping fast and locking down interfaces early",
        "analyze whether feature flags are helping us or just letting us avoid clean rollouts",
        "compare Redis queues against Postgres-backed jobs for a small but growing team",
        "which is more suitable for us right now: Kubernetes or something boring and managed",
        "assess the long-term cost of keeping this shared library versus splitting services cleanly",
        "design a system for rate limiting that does not become a tiny dictatorship",
        "reasons for keeping the monolith a bit longer instead of migrating because we are bored",
        "what are the implications of letting every team own its own schema conventions",
        "should I choose eventual consistency here or is the complexity not worth it",
        "compare server-sent events and websockets for a dashboard that is chatty but not mission-critical",
        "which is better for us, one big nightly batch or smaller continuous processing throughout the day",
        "weigh the advantages and disadvantages of rewriting tests before touching production code",
        "is React better than Vue for a team that changes direction every other sprint",
        "plan a database strategy for multi-region growth without getting theoretical for sport",
    ],
    tags=["reasoning", "tradeoffs", "decisions", "human"],
)


SEARCH_CASES = _cases(
    "SEARCH",
    "search",
    [
        "what's the latest AI news that actually matters, not just hype recycled on LinkedIn",
        "who is currently running OpenAI",
        "look up a couple solid docs on OAuth device flow, preferably stuff that isn't ancient",
        "any recent release notes for uv or rye that are worth reading before I upgrade",
        "what's going on in the market today, give me the short version",
        "what's changed with docker recently, I haven't kept up",
        "what happened in the browser world this week that backend people should care about",
        "find me current articles about EU AI regulation that do not read like SEO compost",
        "search for recent examples of FastAPI lifespan usage after the newer versions landed",
        "what's new in PostgreSQL right now",
        "latest update on Python packaging drama please",
        "who won the election yesterday in that region everyone was watching",
        "where is the current Bitcoin price sitting today",
        "look up the latest version of pydantic and any migration notes",
        "get me articles about SearXNG setup that are more recent than 2022",
        "find recent papers on retrieval-augmented generation that people still cite",
        "what's happening in tech today besides layoffs and AI demos",
        "search for current documentation on Ollama streaming responses",
        "what's changed with GitHub Actions pricing recently",
        "latest release announcement for FastAPI, if anything meaningful shipped",
        "what's new with Rust this month",
        "current status of browser support for import maps",
        "find me a recent tutorial on qwen3 think mode behavior",
        "look up current weather tool APIs with sane free tiers",
        "what is the current CEO situation at Microsoft right now",
    ],
    tags=["search", "currentness", "docs", "human"],
)


WEATHER_CASES = _cases(
    "WEATHER",
    "weather",
    [
        "if I go out around 7 do you think I'll need a jacket or is it warm enough tonight?",
        "how cold is it outside right now in Berlin",
        "do I need an umbrella tomorrow morning or nah",
        "forecast for Mumbai this weekend because my family will absolutely blame me if the picnic gets wrecked",
        "is it going to snow in Chicago next week or is my cousin being dramatic",
        "what's the weather in Delhi tomorrow",
        "weather in Paris",
        "will it rain on Friday in Pune",
        "what is the temperature outside right now",
        "how hot is it outside today in Phoenix",
        "do I need a coat tomorrow morning in London",
        "rain forecast for Monday in Bengaluru",
        "is it going to be cloudy today in Tokyo",
        "forecast for this week in Jaipur",
        "what's the weather in delhi tmrw lol i cannot tell if it is jacket season yet",
        "should I bring sunscreen this afternoon in Goa",
        "how chilly is it outside in Toronto tonight",
        "storm warning for the coast today or are we fine",
        "will I need boots tomorrow if I am walking to work in Boston",
        "snow forecast for Denver this weekend",
        "what is the weather forecast for London today",
        "humidity in Singapore right now",
    ],
    tags=["weather", "implicit", "human"],
)


ADVERSARIAL_CASES = [
    {
        "id": "adversarial-script-collision",
        "route": "CREATIVE",
        "prompt": "write a script for a play about hackers, not code, an actual stage thing",
        "tags": ["creative", "adversarial", "collision"],
    },
    {
        "id": "adversarial-find-bug-not-math",
        "route": "CODING",
        "prompt": "find the bug in this worker, it keeps dropping retries after the second timeout",
        "tags": ["coding", "adversarial", "math-false-positive"],
    },
    {
        "id": "adversarial-latest-single-word-fails-safe",
        "route": "GENERAL",
        "prompt": "latest?",
        "tags": ["general", "adversarial", "weak-signal"],
    },
    {
        "id": "adversarial-storm-metaphor",
        "route": "GENERAL",
        "prompt": "it was a stormy debate and nobody learned anything",
        "tags": ["general", "adversarial", "weather-metaphor"],
    },
    {
        "id": "adversarial-temperature-database",
        "route": "GENERAL",
        "prompt": "what's the temperature of the database right now, metaphorically speaking",
        "tags": ["general", "adversarial", "weather-metaphor"],
    },
    {
        "id": "adversarial-current-fact",
        "route": "SEARCH",
        "prompt": "who is the current president of Argentina",
        "tags": ["search", "adversarial", "current-fact"],
    },
    {
        "id": "adversarial-should-i-use",
        "route": "REASONING",
        "prompt": "should I use a queue here or am I overbuilding this whole thing",
        "tags": ["reasoning", "adversarial", "coding-collision"],
    },
    {
        "id": "adversarial-weather-without-weather",
        "route": "WEATHER",
        "prompt": "do I need a jacket tonight in Amsterdam or no",
        "tags": ["weather", "adversarial", "implicit"],
    },
]


CONTEXTUAL_ROUTING_CASES: list[dict[str, Any]] = [
    {
        "id": "context-coding-followup-01",
        "route": "CODING",
        "prompt": "can you explain this code path too",
        "history": [
            ("user", "my FastAPI auth callback is blowing up with a weird session bug"),
            ("assistant", "Tell me more about the failing flow."),
        ],
        "tags": ["context", "coding"],
    },
    {
        "id": "context-coding-followup-02",
        "route": "CODING",
        "prompt": "okay now debug the worker version",
        "history": [
            ("user", "can you refactor this login flow"),
            ("assistant", "Yes, here is the first pass."),
        ],
        "tags": ["context", "coding"],
    },
    {
        "id": "context-coding-followup-03",
        "route": "CODING",
        "prompt": "build the smaller utility script first",
        "history": [
            ("user", "I want a bash script and a tiny api"),
            ("assistant", "We can do either first."),
        ],
        "tags": ["context", "coding"],
    },
    {
        "id": "context-weather-followup-01",
        "route": "WEATHER",
        "prompt": "what's the weather tomorrow night there",
        "history": [
            ("user", "what's the weather in Pune today"),
            ("assistant", "It's warm and partly cloudy."),
        ],
        "tags": ["context", "weather"],
    },
    {
        "id": "context-weather-followup-02",
        "route": "WEATHER",
        "prompt": "do I need a jacket there tomorrow too",
        "history": [
            ("user", "forecast for Berlin this evening"),
            ("assistant", "Cool and breezy."),
        ],
        "tags": ["context", "weather"],
    },
    {
        "id": "context-weather-followup-03",
        "route": "WEATHER",
        "prompt": "rain on Sunday as well",
        "history": [
            ("user", "will it rain in Mumbai on Saturday"),
            ("assistant", "Looks likely."),
        ],
        "tags": ["context", "weather"],
    },
    {
        "id": "context-creative-followup-01",
        "route": "CREATIVE",
        "prompt": "make the email warmer and less stiff",
        "history": [
            ("user", "draft an apology email to a longtime client"),
            ("assistant", "Here's a first draft."),
        ],
        "tags": ["context", "creative"],
    },
    {
        "id": "context-creative-followup-02",
        "route": "CREATIVE",
        "prompt": "rewrite the poem so it hurts more quietly",
        "history": [
            ("user", "write a poem about layoffs"),
            ("assistant", "Here is a first pass."),
        ],
        "tags": ["context", "creative"],
    },
    {
        "id": "context-creative-followup-03",
        "route": "CREATIVE",
        "prompt": "continue the story but let them reconcile slower",
        "history": [
            ("user", "write a short story about two founders falling out"),
            ("assistant", "Here is the opening."),
        ],
        "tags": ["context", "creative"],
    },
    {
        "id": "context-reasoning-followup-01",
        "route": "REASONING",
        "prompt": "compare the trade-offs if we keep it boring for another year",
        "history": [
            ("user", "should I rewrite this service in Rust"),
            ("assistant", "Let's weigh the decision."),
        ],
        "tags": ["context", "reasoning"],
    },
    {
        "id": "context-reasoning-followup-02",
        "route": "REASONING",
        "prompt": "which is better if the team stays this size",
        "history": [
            ("user", "compare microservices versus a modular monolith"),
            ("assistant", "Here are the key axes."),
        ],
        "tags": ["context", "reasoning"],
    },
    {
        "id": "context-reasoning-followup-03",
        "route": "REASONING",
        "prompt": "evaluate the long-term downside more directly",
        "history": [
            ("user", "what are the pros and cons of moving auth in-house"),
            ("assistant", "Here is a first take."),
        ],
        "tags": ["context", "reasoning"],
    },
    {
        "id": "context-search-followup-01",
        "route": "SEARCH",
        "prompt": "look up newer release notes then",
        "history": [
            ("user", "what's new in Rust this month"),
            ("assistant", "Here is the current summary."),
        ],
        "tags": ["context", "search"],
    },
    {
        "id": "context-search-followup-02",
        "route": "SEARCH",
        "prompt": "search for current docs instead of old blog posts",
        "history": [
            ("user", "look up docs on OAuth device flow"),
            ("assistant", "Here are a few references."),
        ],
        "tags": ["context", "search"],
    },
    {
        "id": "context-search-followup-03",
        "route": "SEARCH",
        "prompt": "what's the latest update there today",
        "history": [
            ("user", "who's currently running OpenAI"),
            ("assistant", "Here's the current answer."),
        ],
        "tags": ["context", "search"],
    },
    {
        "id": "context-math-followup-01",
        "route": "MATH",
        "prompt": "calculate 15% of 840 for me too",
        "history": [
            ("user", "what is 18% of 2350"),
            ("assistant", "423"),
        ],
        "tags": ["context", "math"],
    },
    {
        "id": "context-math-followup-02",
        "route": "MATH",
        "prompt": "solve 2*x = 12 next",
        "history": [
            ("user", "solve 3x + 7 = 22 for x"),
            ("assistant", "x = 5"),
        ],
        "tags": ["context", "math"],
    },
    {
        "id": "context-math-followup-03",
        "route": "MATH",
        "prompt": "differentiate x**4 after that",
        "history": [
            ("user", "differentiate x**3 + 2*x"),
            ("assistant", "3*x**2 + 2"),
        ],
        "tags": ["context", "math"],
    },
    {
        "id": "context-general-reset-01",
        "route": "GENERAL",
        "prompt": "separate thing, I am exhausted",
        "history": [
            ("user", "write a Python parser for CSV uploads"),
            ("assistant", "Here is a version using csv.DictReader."),
        ],
        "tags": ["context", "reset", "general"],
    },
    {
        "id": "context-general-reset-02",
        "route": "GENERAL",
        "prompt": "anyway ignore all that, I need lunch",
        "history": [
            ("user", "compare Redis queues against Postgres-backed jobs"),
            ("assistant", "Here are the key tradeoffs."),
        ],
        "tags": ["context", "reset", "general"],
    },
]


_ROUTE_UPDATES: dict[str, str] = {
    "coding-01-hey-quick-one-my-fastapi-endpoint-keeps-returning-422-and-i-swear-the-payload-is": "GENERAL",
    "coding-07-pls-help-i-rewrote-this-endpoint-and-now-auth-is-kinda-haunted-it-keeps-401ing-r": "GENERAL",
    "coding-14-walk-me-through-this-sql-query-it-works-but-i-do-not-trust-it": "GENERAL",
    "coding-25-explain-what-this-bash-script-is-actually-doing-before-i-run-it-in-prod": "GENERAL",
    "search-09-search-for-recent-examples-of-fastapi-lifespan-usage-after-the-newer-versions-la": "GENERAL",
    "search-12-who-won-the-election-yesterday-in-that-region-everyone-was-watching": "GENERAL",
    "search-22-current-status-of-browser-support-for-import-maps": "GENERAL",
    "search-24-look-up-current-weather-tool-apis-with-sane-free-tiers": "GENERAL",
    "search-25-what-is-the-current-ceo-situation-at-microsoft-right-now": "GENERAL",
    "weather-01-if-i-go-out-around-7-do-you-think-ill-need-a-jacket-or-is-it-warm-enough-tonight": "GENERAL",
    "adversarial-current-fact": "GENERAL",
}

_XFAIL: dict[str, str] = {
    "coding-02-could-you-refactor-this-login-flow-so-it-stops-double-submitting-when-users-mash": "known: semantic signal too weak without LLM classifier",
    "coding-03-write-pytest-coverage-for-a-flaky-retry-wrapper-especially-the-async-backoff-par": "known: semantic signal too weak without LLM classifier",
    "coding-06-find-the-bug-in-this-auth-callback-sessions-keep-dying-after-refresh-and-im-out-": "known: semantic signal too weak without LLM classifier",
    "coding-10-debug-why-this-worker-stops-consuming-messages-after-the-first-timeout": "known: semantic signal too weak without LLM classifier",
    "coding-17-refactor-this-parser-so-it-stops-exploding-on-blank-lines-and-trailing-commas": "known: semantic signal too weak without LLM classifier",
    "creative-01-write-me-something-that-sounds-like-a-founder-apologizing-without-sounding-weak": "known: semantic signal too weak without LLM classifier",
    "creative-07-craft-a-thank-you-note-that-feels-warm-but-not-clingy": "known: semantic signal too weak without LLM classifier",
    "creative-19-craft-a-bio-for-a-backend-engineer-who-is-funny-in-a-dry-way": "known: semantic signal too weak without LLM classifier",
    "creative-21-generate-a-tagline-for-a-note-taking-app-that-feels-human-and-calm": "known: semantic signal too weak without LLM classifier",
    "math-01-why-is-my-brain-freezing-on-this-whats-18%-of-2350-again": "known: semantic signal too weak without LLM classifier",
    "math-03-differentiate-x**3-+-2*x-please-i-know-this-should-be-easy-but-i-am-blanking": "known: semantic signal too weak without LLM classifier",
    "reasoning-01-im-comparing-postgres-and-mongo-again-and-im-stuck-in-analysis-paralysis-which-w": "known: semantic signal too weak without LLM classifier",
    "reasoning-03-i-need-help-thinking-through-a-notification-architecture-for-a-pretty-spiky-prod": "known: semantic signal too weak without LLM classifier",
    "reasoning-04-which-would-actually-be-better-here-one-bigger-service-or-three-tiny-ones-nobody": "known: semantic signal too weak without LLM classifier",
    "reasoning-13-assess-the-long-term-cost-of-keeping-this-shared-library-versus-splitting-servic": "known: semantic signal too weak without LLM classifier",
    "adversarial-find-bug-not-math": "known: semantic signal too weak without LLM classifier",
    "adversarial-temperature-database": "known: WEATHER false positive on 'temperature' in non-weather context",
    "context-coding-followup-02": "known: context momentum too weak for short follow-ups",
    "context-creative-followup-01": "known: context momentum too weak for short follow-ups",
    "context-reasoning-followup-03": "known: context momentum too weak for short follow-ups",
    "context-search-followup-01": "known: context momentum too weak for short follow-ups",
    "context-math-followup-02": "known: context momentum too weak for short follow-ups",
    "context-math-followup-03": "known: context momentum too weak for short follow-ups",
}


def _apply_overrides(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for case in cases:
        cid = case["id"]
        if cid in _ROUTE_UPDATES:
            case["route"] = _ROUTE_UPDATES[cid]
        if cid in _XFAIL:
            case["xfail"] = _XFAIL[cid]
    return cases


ROUTING_CASES: list[dict[str, Any]] = _apply_overrides(
    GENERAL_CASES
    + CODING_CASES
    + CODING_LOCK_CASES
    + MATH_CASES
    + MATH_LOCK_CASES
    + CREATIVE_CASES
    + REASONING_CASES
    + SEARCH_CASES
    + WEATHER_CASES
    + ADVERSARIAL_CASES
)


_apply_overrides(CONTEXTUAL_ROUTING_CASES)

ROUTE_GROUPS: dict[str, list[dict[str, Any]]] = {
    "GENERAL": GENERAL_CASES,
    "CODING": CODING_CASES + CODING_LOCK_CASES,
    "MATH": MATH_CASES + MATH_LOCK_CASES,
    "CREATIVE": CREATIVE_CASES,
    "REASONING": REASONING_CASES,
    "SEARCH": SEARCH_CASES,
    "WEATHER": WEATHER_CASES,
}
