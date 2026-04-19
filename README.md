# Research Paper Helper — CSC 446 Mini-project B

An LLM-based agent that helps a student explore NLP research topics. Built on
the agent loop pattern from `demo-campus-assistant.py` in the course starter
repo, extended with four research-paper tools and a Telegram bot interface.

**Student:** Edwin Kiptoo
**Course:** CSC 446 — Natural Language Processing (Spring 2026)
**Instructor:** Dr. Gregorio Toscano

## What it does

The agent has four tools that operate over a local corpus of 30 arXiv paper
abstracts spanning transformers, retrieval-augmented generation, and LLM
agents:

| Tool               | Purpose                                               |
|--------------------|-------------------------------------------------------|
| `search_papers`    | Semantic search (sentence-transformers) over corpus   |
| `summarize`        | 2–3 sentence summary of an abstract (LLM-generated)   |
| `extract_keywords` | 5–7 key technical terms (LLM-generated)               |
| `compare`          | Similarities and differences between two abstracts    |

The agent itself is Qwen2.5-3B-Instruct running locally through pure
`transformers`, using `apply_chat_template(..., tools=...)` and `<tool_call>`
JSON parsing — the same pattern as `demo-campus-assistant.py`.

## Files

- `research_paper_helper.py` — main agent (tools, agent loop, CLI, Telegram)
- `build_corpus.py` — one-time script to fetch abstracts from arXiv
- `papers.json` — the paper corpus (30 abstracts, ~50 KB, pre-built)
- `requirements.txt` — pinned Python dependencies
- `README.md` — this file

## Setup

Tested on Python 3.11 / Linux / CUDA 12.8 with an RTX 5090. Any CUDA
12.x-compatible GPU with ~8 GB of free VRAM works; CPU fallback runs but is
slow enough that you will not want to demo over Telegram.

```bash
# 1. Create a clean environment
conda create -n csc446 python=3.11 -y
conda activate csc446

# 2. Install PyTorch first (the default PyPI wheel is CPU-only).
#    For CUDA 12.8 (latest drivers on RTX 30xx/40xx/50xx):
pip install torch --index-url https://download.pytorch.org/whl/cu128
#    For CUDA 12.1 (widely supported fallback):
# pip install torch --index-url https://download.pytorch.org/whl/cu121
#    For CPU-only (slow):
# pip install torch

# 3. Install remaining dependencies
pip install -r requirements.txt

# 4. (Optional) Rebuild the corpus — pre-built papers.json is included
python build_corpus.py
```

**First-run note:** the first time you run the agent it will download two
models from Hugging Face:

- `Qwen/Qwen2.5-3B-Instruct` (~6 GB, 1–3 minutes)
- `sentence-transformers/all-MiniLM-L6-v2` (~90 MB, ~5 seconds)

Both are cached in `~/.cache/huggingface/hub/` after the first run. Subsequent
startups take ~3 seconds.

## Running

### CLI mode (local, for testing)

```bash
python research_paper_helper.py
```

Interactive prompt. Type questions, get replies. Type `quit` to exit. Tool
calls are printed to the terminal with truncated results for readability.

### Telegram mode (for the demo)

```bash
# Get a bot token from @BotFather on Telegram, then:
export TELEGRAM_BOT_TOKEN="your-token-here"
python research_paper_helper.py --telegram
```

The terminal will print `Research Paper Helper — Telegram bot is running.`
when ready. Send `/start` to your bot on Telegram to begin.

## Example interactions

- `Find papers about attention mechanisms` — triggers `search_papers`
- `Summarize id:2410.02703v2` — triggers `summarize` via the `id:` lookup
- `Extract keywords from id:2005.00928v2` — triggers `extract_keywords`
- `Find papers on RAG benchmarking and compare the top two` — chains
  `search_papers` then `compare` in a single agent turn

## Runtime expectations

On an RTX 5090:
- Model load (first run of each session): ~3 seconds
- Single-tool query (`search_papers` only): ~2–3 seconds
- Summarize / keywords / compare (one LLM-driven tool): ~3–5 seconds
- Multi-step chain (search + compare): ~6–12 seconds

Slower GPUs will scale roughly linearly; a ~10x slower GPU will feel
noticeable but still usable in CLI mode.

## Design notes

- Pure `transformers` (not `smolagents`) to mirror `demo-campus-assistant.py`
  exactly and to keep tool-call parsing visible for debugging.
- Tools accept either raw text or a paper reference in the form `id:<arxiv_id>`
  so the agent can cleanly chain `search_papers` → other tools using the IDs
  returned from the search.
- Telegram handler uses `asyncio.Lock` + `run_in_executor` so concurrent user
  messages do not race on the model's KV cache.
- Max 8 iterations per agent turn; tool errors (bad IDs, malformed JSON,
  unknown tools) are surfaced to the model as structured error messages so
  it can retry or respond gracefully.

## Troubleshooting

**"The following generation flags are not valid and may be ignored: ['temperature', 'top_p', 'top_k']"**
Harmless. Qwen's `generation_config.json` ships with sampling parameters,
but the agent uses greedy decoding (`do_sample=False`), so those parameters
are ignored.

**"The attention mask is not set and cannot be inferred from input..."**
Harmless. Appears only during the first internal `llm_complete` call if the
prompt happens to have no padding. The attention mask is set correctly for
the main agent loop.

**"ValueError: Using a `device_map` ... requires `accelerate`"**
Run `pip install accelerate`. This should have been installed by
`requirements.txt`, but if you skipped that step it will surface here.

**Telegram bot doesn't respond**
Check (1) that `TELEGRAM_BOT_TOKEN` is exported in the same shell you ran
the script from (`echo "${TELEGRAM_BOT_TOKEN:0:10}..."` should show the
first 10 characters), (2) that you messaged your own bot and not a
different one, and (3) that the terminal is still showing the "Bot is
running" banner and has not crashed.
