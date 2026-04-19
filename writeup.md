# Research Paper Helper — Reflection

**Student:** Edwin Kiptoo
**Course:** CSC 446 — Natural Language Processing (Spring 2026)
**Instructor:** Dr. Gregorio Toscano

---

## 1. Which project did you choose and why?

I chose **Option B: Research Paper Helper** for three reasons. First, every tool in this project is read-only and deterministic in behavior — there is no `exec` of model-generated code (as in Option D) and no open-ended student-answer grading (as in Option C), both of which risk unpredictable failure during a live demo. Second, the project maps cleanly onto material from both Lecture 7 (RAG) and Lecture 8 (agents): the `search_papers` tool is essentially a retrieval step, while the agent loop on top of it is classic tool-use. Lecture 8 explicitly framed this combination as the shape of real production systems, and I wanted to build exactly that. Third, a static arXiv abstract corpus makes the demo stable — retrievals are reproducible and the grader can replay any query against the same 30 papers, which keeps evaluation honest.

## 2. What design decisions did you make?

The most consequential decision was to use **pure `transformers` rather than `smolagents`**, mirroring `demo-campus-assistant.py` exactly. This gave me visible `<tool_call>` parsing (useful for the screencast and for debugging), full control over the iteration cap, and structural alignment with the starter code the assignment points to as its reference.

The second decision was to let every tool accept either raw text or a paper reference in the form `id:<arxiv_id>`, and to use **sentence-transformers (`all-MiniLM-L6-v2`)** for retrieval rather than TF-IDF. The `id:` convention makes multi-step chaining clean — `search_papers` returns papers tagged with IDs, which the agent then feeds into `summarize`, `extract_keywords`, or `compare`. I observed the agent correctly extracting two IDs from a search result and feeding them into `compare` in a single turn, which is exactly the multi-step behavior the agent loop is supposed to enable. Semantic retrieval adds modest value on top: queries like "papers about making RAG more accurate" still surface the right results even when none of those words appear in any title. At a 30-paper corpus the speed cost is negligible.

## 3. Where did the agent fail, and how did you handle it?

During edge-case testing I observed two real failure modes. **First**, when asked a purely conversational question like "What tools do you have?", the agent interpreted it as a topic query and launched a multi-tool search instead of answering directly. This is a known weakness of small models at 3B scale — intent classification between "use a tool" and "answer from system-prompt knowledge" is unreliable. I attempted a system-prompt hardening which partially reduced the eager tool use but did not eliminate it. **Second**, when asked "summarize the first paper" with no prior search in the session, the agent hallucinated a plausible-looking but non-existent arXiv ID (`1906.08237v2`) and passed it to `summarize`. The tool correctly rejected the bad ID and the user saw a polite "paper not found" reply — so the *failure handling* worked, but the hallucination itself did not go away. The underlying architectural issue is that `run_agent()` is stateless per message, so the agent has no memory of prior searches. I take this as a useful distinction: **graceful failure is a different engineering goal from correct reasoning**. Across all three edge-case tests no crash occurred and every reply was coherent, which satisfies the graceful-failure goal even when the agent's reasoning itself was imperfect. The fixes for the reasoning side require either a larger model or persistent session state, both beyond the scope of this assignment.

## 4. What would you improve with more time?

The most valuable improvement would be **session-scoped memory** in the Telegram handler — keeping the message list across turns within the same chat so "summarize the first paper" has context to refer to. This would eliminate the ID hallucination failure directly. A second improvement would be **constrained decoding** for tool-call formatting so malformed JSON becomes impossible by construction (Qwen occasionally drops a closing brace). A third would be **a larger, more carefully curated corpus** — 30 papers are enough to demonstrate the system, but a 200-paper corpus with structured metadata (venues, citation counts) would make `compare` and `search_papers` noticeably more useful. Finally, I would experiment with **`Qwen2.5-7B-Instruct`** — at 7B, intent classification improves significantly, which would likely fix the "what tools do you have?" failure mode without any prompt engineering.
