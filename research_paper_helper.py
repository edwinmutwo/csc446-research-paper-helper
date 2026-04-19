"""
Mini-project B: Research Paper Helper Agent

A local LLM agent that helps students explore a research topic. Provides four
tools over a corpus of arXiv paper abstracts:

  - search_papers(query, top_k)   — semantic search over the corpus
  - summarize(text_or_id)         — 2-3 sentence summary of an abstract
  - extract_keywords(text_or_id)  — key technical terms from an abstract
  - compare(paper_a, paper_b)     — similarities and differences

Corpus: papers.json (built by build_corpus.py — run that first).

Run locally (CLI):
  python research_paper_helper.py

Run via Telegram:
  export TELEGRAM_BOT_TOKEN="your-token-here"
  python research_paper_helper.py --telegram

Based on demo-campus-assistant.py from the CSC-446/08-agentic starter code.
"""

import json
import os
import re
import sys
import time
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer

# ── Configuration ──────────────────────────────────────

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
PAPERS_FILE = "papers.json"
MAX_ITERATIONS = 8       # max agent loop turns before stopping
AGENT_MAX_TOKENS = 512   # token budget per agent turn
TOOL_PRINT_LIMIT = 120   # truncate tool output in console to this many chars

# ── Load the papers corpus ─────────────────────────────

if not os.path.exists(PAPERS_FILE):
    raise SystemExit(
        f"ERROR: {PAPERS_FILE} not found. Run `python build_corpus.py` first."
    )

with open(PAPERS_FILE, "r", encoding="utf-8") as f:
    PAPERS = json.load(f)

print(f"Loaded {len(PAPERS)} papers from {PAPERS_FILE}.")

PAPERS_BY_ID = {p["id"]: p for p in PAPERS}

# ── Load the main LLM ──────────────────────────────────

print(f"Loading {MODEL_ID}...")
t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, device_map="auto", dtype="auto",
)
print(f"  Loaded in {time.time() - t0:.1f}s on {next(model.parameters()).device}")

# ── Load the embedding model and index the corpus ──────

print(f"Loading embedding model {EMBED_MODEL_ID}...")
t0 = time.time()
embedder = SentenceTransformer(EMBED_MODEL_ID, device="cuda")
print(f"  Loaded in {time.time() - t0:.1f}s")

print(f"Embedding {len(PAPERS)} paper abstracts...")
t0 = time.time()
corpus_texts = [f"{p['title']}. {p['abstract']}" for p in PAPERS]
CORPUS_EMBEDDINGS = embedder.encode(
    corpus_texts,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=False,
)
print(f"  Embedded in {time.time() - t0:.1f}s. Shape: {CORPUS_EMBEDDINGS.shape}")

# ── Internal LLM helper (used by summarize/keywords/compare) ───

_TOOLCALL_TAG_RE = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)

def llm_complete(prompt: str, max_new_tokens: int = 180) -> str:
    """Run one forward pass of Qwen on a plain prompt, return cleaned text."""
    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    outputs = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=False,
    )
    generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    # If the inner LLM emits tool-call tags, strip them — they would confuse
    # the outer agent loop's regex parser.
    text = _TOOLCALL_TAG_RE.sub("", text).strip()
    return text

# ── Helper: resolve a paper ID or raw text to an abstract ───

_ID_PATTERN = re.compile(r"^\s*id:\s*([A-Za-z0-9.\-v]+)\s*$")

def _resolve_abstract(text_or_id: str) -> tuple[str, str | None]:
    """Resolve the input to (abstract_text, paper_id).

    - 'id:2410.02703v2' -> looks up abstract, returns (abstract, id)
    - any other text    -> treats as raw abstract text, returns (text, None)
    Returns ('', None) on error — callers must check.
    """
    if not isinstance(text_or_id, str) or not text_or_id.strip():
        return "", None
    m = _ID_PATTERN.match(text_or_id)
    if m:
        paper_id = m.group(1)
        paper = PAPERS_BY_ID.get(paper_id)
        if paper is None:
            return "", paper_id  # signal: ID not found
        return paper["abstract"], paper_id
    return text_or_id.strip(), None

# ── Tool: search_papers ────────────────────────────────

def search_papers(query: str, top_k: int = 3) -> str:
    """Search the paper corpus for abstracts matching the query. Returns the
    top_k most relevant papers with their ID, title, topic, and a short
    abstract preview. Reference returned papers by their 'id:XXXX' when calling
    other tools.

    Args:
        query: The search query describing the topic or keywords of interest.
        top_k: How many papers to return (default 3, max 5).
    """
    if not query or not query.strip():
        return "Error: query must not be empty."
    try:
        k = max(1, min(int(top_k), 5))
    except (TypeError, ValueError):
        k = 3

    try:
        q_emb = embedder.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True,
        )[0]
        scores = CORPUS_EMBEDDINGS @ q_emb
        top_idx = np.argsort(-scores)[:k]
    except Exception as e:
        return f"Error during search: {type(e).__name__}: {e}"

    lines = [f"Top {k} papers for: \"{query}\""]
    for rank, idx in enumerate(top_idx, start=1):
        p = PAPERS[int(idx)]
        preview = p["abstract"][:250].rstrip() + ("..." if len(p["abstract"]) > 250 else "")
        lines.append(
            f"\n[{rank}] id:{p['id']}  ({p['topic']}, {p['published']})  "
            f"score={scores[int(idx)]:.3f}\n"
            f"    title: {p['title']}\n"
            f"    abstract: {preview}"
        )
    return "\n".join(lines)

# ── Tool: summarize ────────────────────────────────────

def summarize(text_or_id: str) -> str:
    """Produce a concise 2-3 sentence summary of a paper abstract. Accepts
    either raw abstract text, or a reference in the form 'id:XXXX' where XXXX
    is a paper ID returned by search_papers.

    Args:
        text_or_id: Either an abstract string, or 'id:<paper_id>' to look up
            the abstract from the corpus.
    """
    abstract, paper_id = _resolve_abstract(text_or_id)
    if not abstract:
        if paper_id is not None:
            return f"Error: paper id '{paper_id}' not found in corpus."
        return "Error: text_or_id must be an abstract string or 'id:<paper_id>'."

    prompt = (
        "Summarize this research paper abstract in 2-3 sentences. "
        "Focus on the main contribution and method. Do not use bullet points.\n\n"
        f"Abstract:\n{abstract}\n\n"
        "Summary:"
    )
    try:
        summary = llm_complete(prompt, max_new_tokens=160)
        if not summary:
            return "Error: summary generation returned empty text."
        prefix = f"Summary of {paper_id}:\n" if paper_id else "Summary:\n"
        return prefix + summary
    except Exception as e:
        return f"Error generating summary: {type(e).__name__}: {e}"

# ── Tool: extract_keywords ─────────────────────────────

def extract_keywords(text_or_id: str) -> str:
    """Extract 5-7 key technical terms from a paper abstract, comma-separated.
    Accepts either raw abstract text or 'id:<paper_id>'.

    Args:
        text_or_id: Either an abstract string, or 'id:<paper_id>' to look up
            the abstract from the corpus.
    """
    abstract, paper_id = _resolve_abstract(text_or_id)
    if not abstract:
        if paper_id is not None:
            return f"Error: paper id '{paper_id}' not found in corpus."
        return "Error: text_or_id must be an abstract string or 'id:<paper_id>'."

    prompt = (
        "Extract 5 to 7 key technical terms from this abstract. "
        "Output only a single comma-separated list, no numbering, no explanation.\n\n"
        f"Abstract:\n{abstract}\n\n"
        "Keywords:"
    )
    try:
        raw = llm_complete(prompt, max_new_tokens=80)
        # Normalize: take the first line, drop any trailing commentary.
        first_line = raw.split("\n")[0].strip().rstrip(".")
        if not first_line:
            return "Error: keyword extraction returned empty result."
        prefix = f"Keywords for {paper_id}: " if paper_id else "Keywords: "
        return prefix + first_line
    except Exception as e:
        return f"Error extracting keywords: {type(e).__name__}: {e}"

# ── Tool: compare ──────────────────────────────────────

def compare(paper_a: str, paper_b: str) -> str:
    """Compare two paper abstracts and report the main similarity and key
    difference. Each argument can be either a raw abstract or 'id:<paper_id>'.

    Args:
        paper_a: First paper — abstract text or 'id:<paper_id>'.
        paper_b: Second paper — abstract text or 'id:<paper_id>'.
    """
    abs_a, id_a = _resolve_abstract(paper_a)
    abs_b, id_b = _resolve_abstract(paper_b)
    if not abs_a:
        return f"Error: paper_a not resolvable " \
               f"({'id not found: ' + id_a if id_a else 'empty or invalid input'})."
    if not abs_b:
        return f"Error: paper_b not resolvable " \
               f"({'id not found: ' + id_b if id_b else 'empty or invalid input'})."

    prompt = (
        "Compare these two research paper abstracts. In 3-4 sentences total, "
        "state the main similarity and the key difference. Be specific.\n\n"
        f"PAPER A:\n{abs_a}\n\n"
        f"PAPER B:\n{abs_b}\n\n"
        "Comparison:"
    )
    try:
        comparison = llm_complete(prompt, max_new_tokens=220)
        if not comparison:
            return "Error: comparison generation returned empty text."
        label_a = id_a if id_a else "paper A"
        label_b = id_b if id_b else "paper B"
        return f"Comparison of {label_a} vs {label_b}:\n{comparison}"
    except Exception as e:
        return f"Error generating comparison: {type(e).__name__}: {e}"

# ── Tool registry (agent loop dispatches through this) ───

TOOLS = {
    "search_papers": search_papers,
    "summarize": summarize,
    "extract_keywords": extract_keywords,
    "compare": compare,
}

tool_functions = [search_papers, summarize, extract_keywords, compare]

# ── System prompt ──────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a research paper assistant. Your corpus contains 30 NLP papers "
    "on transformers, retrieval-augmented generation, and language model agents.\n\n"
    "You have four tools:\n"
    "  - search_papers(query, top_k): semantic search over the corpus.\n"
    "  - summarize(text_or_id): 2-3 sentence summary of an abstract.\n"
    "  - extract_keywords(text_or_id): list of 5-7 key technical terms.\n"
    "  - compare(paper_a, paper_b): similarities and differences.\n\n"
    "Workflow:\n"
    "  1. When the user asks about a topic, call search_papers first.\n"
    "  2. Each result has an id like 'id:2410.02703v2'. Use that exact format "
    "when referring to papers in later tool calls (summarize, keywords, compare).\n"
    "  3. Answer directly, without a tool, when the user asks something "
    "general or conversational.\n"
    "  4. When you have enough information, give a concise final answer. "
    "Do not repeat tool output verbatim — synthesize it.\n\n"
    "Be concise. Do not narrate the tools you are about to call."
)

# ── Agent loop ─────────────────────────────────────────

def _truncate_for_print(s: str, limit: int = TOOL_PRINT_LIMIT) -> str:
    """Shorten long tool output for console display."""
    s = s.replace("\n", " ").strip()
    if len(s) <= limit:
        return s
    return s[:limit].rstrip() + f"... [total length: {len(s)} chars]"

def run_agent(user_text: str) -> str:
    """Run one agent turn: loop through reason -> tool -> observe -> continue.

    Same structure as demo-campus-assistant.py. Uses transformers 4.x chat
    template with tools= and parses <tool_call> tags from the model output.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]

    for iteration in range(MAX_ITERATIONS):
        try:
            inputs = tokenizer.apply_chat_template(
                messages,
                tools=tool_functions,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(model.device)
        except Exception as e:
            return f"Error applying chat template: {type(e).__name__}: {e}"

        try:
            outputs = model.generate(
                **inputs, max_new_tokens=AGENT_MAX_TOKENS, do_sample=False,
            )
        except Exception as e:
            return f"Error during generation: {type(e).__name__}: {e}"

        generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
        response = tokenizer.decode(generated_ids, skip_special_tokens=True)

        tool_calls = re.findall(
            r"<tool_call>\s*(\{.*?\})\s*</tool_call>", response, re.DOTALL,
        )

        if not tool_calls:
            return response.strip()

        messages.append({"role": "assistant", "content": response})

        for tc_json in tool_calls:
            try:
                tool_request = json.loads(tc_json)
            except json.JSONDecodeError:
                print(f"  [tool] WARNING: malformed JSON in <tool_call>: {tc_json[:80]}")
                messages.append({
                    "role": "tool",
                    "name": "unknown",
                    "content": "Error: the last tool_call JSON was malformed. "
                               "Reformulate the arguments as a valid JSON object.",
                })
                continue

            tool_name = tool_request.get("name") or tool_request.get("tool_name", "")
            arguments = tool_request.get("arguments", {})

            if tool_name not in TOOLS:
                tool_result = (
                    f"Error: unknown tool '{tool_name}'. "
                    f"Available tools: {', '.join(TOOLS.keys())}."
                )
            else:
                try:
                    tool_result = TOOLS[tool_name](**arguments)
                except TypeError as e:
                    tool_result = (
                        f"Error: bad arguments for {tool_name}: {e}. "
                        f"Check the tool signature and try again."
                    )
                except Exception as e:
                    tool_result = (
                        f"Error running {tool_name}: {type(e).__name__}: {e}"
                    )

            print(f"  [tool] {tool_name}({arguments}) "
                  f"→ {_truncate_for_print(str(tool_result))}")

            messages.append({
                "role": "tool", "name": tool_name, "content": str(tool_result),
            })

    return (
        "(stopped after reaching the maximum number of tool-use iterations; "
        "try a simpler question)"
    )

# ── CLI mode ───────────────────────────────────────────

def run_cli():
    print("\n" + "=" * 60)
    print("Research Paper Helper — CSC 446 Mini-project B")
    print("=" * 60)
    print("\nExample questions:")
    print("  - Find papers about attention mechanisms in transformers")
    print("  - Summarize id:2410.02703v2")
    print("  - What are the key terms in the Selective Attention paper?")
    print("  - Compare the top two papers on RAG benchmarking")
    print("  - Find papers on multi-agent systems, then compare the top two")
    print("\nType 'quit' to exit.")
    print("=" * 60)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            break
        reply = run_agent(user_input)
        print(f"\nAssistant: {reply}")


# ── Telegram mode ──────────────────────────────────────

import asyncio

# Lock so concurrent messages do not call model.generate() in parallel
# (transformers generation is not thread-safe, and the 5090 can only hold
# one KV cache at a time for this loop).
_GEN_LOCK = asyncio.Lock()

TELEGRAM_MAX_LEN = 4000   # Telegram hard limit is 4096; leave headroom.
TELEGRAM_INTRO = (
    "Hello! I'm a research paper assistant for 30 NLP papers on transformers, "
    "retrieval-augmented generation, and language model agents.\n\n"
    "Try asking:\n"
    "  - Find papers about attention mechanisms\n"
    "  - Summarize id:2410.02703v2\n"
    "  - Find papers on RAG benchmarking and compare the top two\n"
    "  - Extract keywords from the Selective Attention paper\n\n"
    "Type /help to see this again."
)


def _truncate_for_telegram(text: str, limit: int = TELEGRAM_MAX_LEN) -> str:
    """Telegram caps messages at 4096 chars. Leave headroom + add a marker
    if we had to cut the reply."""
    if len(text) <= limit:
        return text
    return text[: limit - 20].rstrip() + "\n\n[...truncated]"


async def _run_agent_async(user_text: str) -> str:
    """Run the synchronous agent loop in a thread so it does not block the
    Telegram event loop. Serialize calls via _GEN_LOCK so two users do not
    hit model.generate() concurrently."""
    async with _GEN_LOCK:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, run_agent, user_text)


def run_telegram():
    from telegram import Update
    from telegram.ext import (
        ApplicationBuilder, CommandHandler, MessageHandler,
        ContextTypes, filters,
    )

    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit(
            "Set TELEGRAM_BOT_TOKEN env var first.\n"
            "  export TELEGRAM_BOT_TOKEN=\"your-token\""
        )

    async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
        await update.message.reply_text(TELEGRAM_INTRO)

    async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
        await update.message.reply_text(TELEGRAM_INTRO)

    async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
        user_text = (update.message.text or "").strip()
        if not user_text:
            return
        print(f"\n[telegram] user: {user_text[:80]}")
        try:
            reply = await _run_agent_async(user_text)
        except Exception as e:
            print(f"[telegram] ERROR: {type(e).__name__}: {e}")
            reply = f"Sorry, something went wrong: {type(e).__name__}"
        reply = _truncate_for_telegram(reply)
        await update.message.reply_text(reply)
        print(f"[telegram] reply: {reply[:80]}")

    app = ApplicationBuilder().token(token).build()
    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    print("\n" + "=" * 60)
    print("Research Paper Helper — Telegram bot is running.")
    print("Send /start to your bot on Telegram to begin.")
    print("Press Ctrl+C to stop.")
    print("=" * 60)
    app.run_polling()

# ── Main ───────────────────────────────────────────────

if __name__ == "__main__":
    if "--telegram" in sys.argv:
        run_telegram()
    else:
        run_cli()
