# Public prompts: router training labels

These are real prompts from many people, so the router doesn't only learn one author's phrasing. `devtools/public_data.py` describes the sources, the build and the load.

- `labels.jsonl` is committed and holds `{id, task, live}` per prompt.
- The prompt text (`pool.jsonl`) is third-party data. It's gitignored and rebuilt with `python -m devtools.public_data build`.
- The data is train-only. Near-duplicates of eval material are dropped at load.

## How to label

Follow the guide in `../README.md`. Its task and live definitions and its boundary decisions all apply. Each label answers one question: **where should Krishna send this message, and does the answer need fresh information?** Label the *last* user message. `ctx` is the earlier turn, if there is one.

These rules cover prompt types that public chat data has a lot of:

| Prompt | Label |
|---|---|
| role-play, "act as …", "continue the story", fan fiction, dialogue, Midjourney/image prompt writing | CREATIVE |
| rewrite / paraphrase / polish / "make it more academic" / expand an essay | CREATIVE |
| fix grammar or spelling only, summarise, translate, explain this text | GENERAL |
| "write a travel guide / article / blog post / product description" | CREATIVE |
| homework: compute a number or solve an equation | MATH |
| homework: pick the right concept (biology, history, economics multiple choice) | GENERAL |
| Excel formulas, LaTeX, regex, VBA, prompts for code generation | CODING |
| "act as a Linux terminal" or a SQL console | CODING |
| questions about the assistant itself ("what version are you?") | GENERAL, none |
| "up-to-date" / "2023" / "latest" information that really changes (prices, rules, schedules, versions) | + web |
| stable facts asked "up to date" (the history of X, how a visa *process* works in general) | none |

- **Live** is judged as if the message were sent today. An old date in the text doesn't make it live, but asking for the current state of something does.
- **Skip** (`{"id": …, "skip": true, "why": "…"}`) only non-English text, empty or garbled text, and text that is only a pasted document with no request. Everything else gets a label, including chit-chat and edgy requests. The router has to route all of it.
