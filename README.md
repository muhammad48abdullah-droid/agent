# Pagewise

A research and study agent for your own documents. It plans multi-step jobs, uses tools, takes actions like saving notes, and cites the page behind every claim.

**Live demo:** https://YOUR-APP-NAME.streamlit.app

<!-- Add a screenshot here: ![Pagewise screenshot](screenshot.png) -->

Upload PDFs, text or Markdown files, then ask for what you need: answers, summaries, quizzes, comparisons, or a revision plan. The agent decides which tools to use and in what order, and cites document facts as `(file.pdf, p.4)`. If the answer isn't in your documents, it says so instead of guessing.

## Features

- **Cited answers.** Each citation is shown as a file and page tag, and a Sources panel under every answer shows the exact passages it was built from.
- **Streaming responses.** Answers appear as they are written, with a note about what the agent is searching for.
- **Mission mode with plan controls.** Give it a goal such as "prepare me for an exam". It proposes a plan that you can **edit, skip or approve** before anything runs. Then it works through the steps on its own: each step uses only the tools its kind allows, results are checked against the pages, failed steps are retried, simplified, or re-planned, and the report is verified and reviewed before you see it.
- **Fact-checked reports.** A verification pass checks every claim against the document. Citations are corrected or added (file, page and section), and anything the document does not support is marked **Not found in document.**
- **Strict-JSON quizzes you can grade.** Quizzes follow a fixed schema (question, options, answer, explanation, difficulty, page reference). Answers are graded by code, not by a model, and questions the verifier could not support are excluded from the score.
- **Distilled memory.** The agent stores only your preferences, a mastery score per topic, and a few short facts. It never stores question text or document content. Weak topics shape later plans.
- **Open any step.** Every mission step shows its retrieved chunks, citations, tool calls, latency and token usage.
- **Guardrails.** Instruction-like text inside documents is removed before any model sees it, passages are wrapped as untrusted data, steps only get the tools they need, and requests outside your documents are refused.
- **Large files.** PDFs are indexed page by page with a progress bar, and big documents are summarized by chunked map-reduce with live progress. Scanned or low-text PDFs are detected and reported instead of being guessed at.
- **A tool-using chat agent.** It chains tools: it searches, reads whole pages, calculates, looks up background, and saves notes. An **Agent steps** panel under each answer shows what it did, and a grounding check flags citations the agent never read.
- **Saved notes.** Quizzes, summaries and plans the agent saves appear in the sidebar and can be downloaded.
- **Free to run.** Works with free tiers of Groq and Google Gemini, or fully offline with Ollama.
- **No heavy dependencies.** Retrieval is BM25 keyword search in pure Python. There is no embedding model to download and no vector database.
- **Simple web interface** built with Streamlit, with an optional access code for public demos.

## Chat mode and Mission mode

| | Chat | Mission |
|---|---|---|
| You send | One question or request | One goal |
| The agent | Answers, using tools as needed | Plans, executes, verifies, retries, re-plans, reviews |
| Checks its own work | Flags weak citations afterwards | Rejects and redoes tasks that fail verification |
| Typical cost | 1 to 6 model calls | 10 to 25 model calls |

Mission mode runs this loop:

```
goal -> plan (2 to 5 tasks, shaped by memory)
     -> for each task: tool loop -> verify against pages read -> retry once with feedback
                                 -> if it still fails: re-plan the remaining tasks
     -> write report -> review it -> fill gaps -> save note + update memory
```

Verification needs no extra model call. It checks that the task produced output, that it read document pages, that it cited them, and that each cited claim's wording appears on the cited page.

## How it works

```
Upload          Index                    Ask
PDF / TXT / MD  split into pages and     request -> agent plans -> calls tools in a loop
                chunks -> index.json     (search, read, calculate, save) -> cited answer
```

The agent loop sends your request and the tool descriptions to the model. The model chooses a tool, the app runs it and returns the result, and this repeats (up to 12 steps) until the model has enough to answer.

| Tool | What the agent uses it for |
|---|---|
| `list_documents` | See which files are available and how many pages each has |
| `search_documents` | Find relevant passages with BM25 keyword search |
| `read_page` | Read one full page when snippets aren't enough |
| `make_plan` | Write a short plan before a multi-part task |
| `create_quiz` | Show an interactive, scored multiple-choice quiz |
| `calculator` | Safe arithmetic, with no `eval` |
| `wikipedia_lookup` | Background the documents don't cover, always labelled as Wikipedia |
| `save_note` | Save a summary, quiz or plan for you to download |

Retrieval details: chunks are built from whole sentences, words are lightly stemmed so `deliveries` matches `delivery`, and chunks that contain the query's word pairs together get a ranking bonus.

## Run it locally

```bash
git clone https://github.com/YOUR-USERNAME/agent.git
cd agent
pip install -r requirements.txt

export LLM_API_KEY="your-key"       # Windows PowerShell: $env:LLM_API_KEY="your-key"
streamlit run app.py
```

By default the app uses Groq. For another provider, also set `LLM_BASE_URL` and `LLM_MODEL`:

| Provider | Cost | `LLM_BASE_URL` | `LLM_MODEL` example |
|---|---|---|---|
| Groq | Free tier | `https://api.groq.com/openai/v1` | `openai/gpt-oss-120b` |
| Google Gemini | Free tier | `https://generativelanguage.googleapis.com/v1beta/openai/` | a current Gemini Flash model |
| Ollama | Free, runs locally | `http://localhost:11434/v1` | `llama3.1` |

Model names and free-tier limits change often. If you see a "model not found" error, check the provider's current model list.

You can also use the command line instead of the web app:

```bash
mkdir docs        # add your files here
python rag_agent.py
```

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub.
2. At [share.streamlit.io](https://share.streamlit.io), create an app from the repo with `app.py` as the main file.
3. Under **Advanced settings → Secrets**, add:

```toml
LLM_API_KEY = "your-key"
LLM_BASE_URL = "https://api.groq.com/openai/v1"
LLM_MODEL = "openai/gpt-oss-120b"
APP_PASSWORD = "choose-an-access-code"   # optional
```

Set `APP_PASSWORD` if you don't want strangers using your API quota. Leave `LLM_API_KEY` out and visitors will be asked for their own key instead.

Uploaded files and the index are stored on temporary disk, so they reset when the app restarts.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit web interface (Chat and Mission modes) |
| `mission.py` | Mission loop: scope check, editable plan, scoped steps, fallbacks, verification pass, review |
| `rag_agent.py` | Indexing (sections, OCR hook, streaming ingest), BM25 search, and the chat agent loop |
| `tools.py` | Typed, scoped tools: `search_doc`, `extract_entities`, `generate_quiz_json`, `grade_attempt` and more |
| `verify.py` | Verification pass for claims and quiz answers |
| `mapreduce.py` | Chunked map-reduce summaries with progress events |
| `schemas.py` | Quiz, page-reference, memory and trace schemas with strict validators |
| `guardrails.py` | Prompt-injection defense, untrusted-data wrapping, output sanitising |
| `memory.py` | Distilled memory: preferences, mastery, short facts |
| `llm.py` | Model calls with rate-limit retry and token accounting |
| `ARCHITECTURE.md` | Design, schemas and data flow |
| `.streamlit/config.toml` | Dark theme and colors |
| `agent.py` | Minimal standalone agent example. It uses the Anthropic API, which is paid. |
| `n8n-ai-agent.json` | No-code n8n agent workflow. Import it through *Import from file* in n8n. |

## Enabling OCR for scanned PDFs (optional)

Scanned PDFs have no text layer, so by default Pagewise detects them, says so, and refuses to guess. To read them with OCR, add `pytesseract` and `pdf2image` to `requirements.txt` and create a `packages.txt` file containing two lines, `tesseract-ocr` and `poppler-utils`. OCR is slow, so it is limited to 60 pages per file. This path needs those system programs, so it has not been exercised in the test setup used for this project; try it with a small scan first.

## Large files

Uploads up to 200 MB are accepted (`.streamlit/config.toml`). Files are hashed and read page by page, so memory use stays modest, and a progress bar shows indexing. Big documents are summarized with chunked map-reduce: at most 10 windows by default (`MAPREDUCE_MAX_WINDOWS`), so the number of model calls stays bounded however large the file is. On the free Streamlit Community Cloud tier (about 1 GB of memory) the very largest files may not fit; run the app locally for those.

## Limitations

- The fact check measures how much of a claim's wording and numbers appear on the cited page. It catches invented figures and unsupported statements well, but it is a heuristic: a heavily paraphrased true claim can be flagged, and a claim that reuses the page's words while changing the meaning can pass.
- Section names come from heading detection (numbered, ALL CAPS, Title Case or Markdown lines). They are right most of the time on clean documents and are omitted when no heading is found.
- Keyword search matches words, not meaning. A question that uses different wording from the document may need a rephrase. The agent retries with synonyms, which covers most cases.
- Scanned PDFs (images of text) are not supported without OCR.
- Mission mode makes many model calls. On free tiers it waits and retries when it hits a rate limit, so a mission can take a few minutes.
- Memory is stored in `memory.json` on the app's disk. On Streamlit Community Cloud it resets when the app restarts.
- Free API tiers have rate limits. Multi-step tasks such as quizzes and plans make several model calls, so they can hit them. Wait a minute and retry.
- The document library and saved notes are stored on the app's disk and shared by every visitor. For a public demo, use `APP_PASSWORD`, or run your own copy for private documents.
- `wikipedia_lookup` needs internet access from wherever the app runs.

## Roadmap

- [ ] Evaluation script that measures answer accuracy and citation correctness
- [ ] Spaced-repetition scheduling built on the saved quiz results
- [ ] Optional semantic search (embeddings) and reranking
- [ ] OCR for scanned PDFs
- [ ] Convert `agent.py` to a free provider

## Security

Never commit API keys. Use environment variables or Streamlit Secrets. The `.gitignore` excludes local documents, the search index, and `.env` files.
