"""
One-time script to fetch paper abstracts from arXiv and save them to papers.json.

Fetches ~10 papers each from three topics (transformers, RAG, LLM agents) for a
total of ~30 papers. Run this once before using the Research Paper Helper:

  python build_corpus.py

Output: papers.json — a list of {id, title, authors, abstract, topic, url,
published} dicts.
"""

import json
import sys
import time
import arxiv

# Three topic queries. Specific enough to stay on-topic, broad enough for variety.
QUERIES = {
    "transformers": "ti:transformer AND abs:attention AND cat:cs.CL",
    "rag": "abs:\"retrieval augmented generation\" AND cat:cs.CL",
    "agents": "abs:\"language model\" AND abs:agent AND cat:cs.CL",
}

PAPERS_PER_TOPIC = 10
MIN_TOTAL_PAPERS = 15  # abort if we end up with fewer than this


def fetch_topic(topic: str, query: str, n: int) -> list:
    """Fetch n papers from arXiv matching the query, tagged with topic.

    Returns an empty list on any error so one failing topic does not kill the
    whole corpus build.
    """
    print(f"  Fetching {n} papers for '{topic}'...", flush=True)
    try:
        search = arxiv.Search(
            query=query,
            max_results=n,
            sort_by=arxiv.SortCriterion.Relevance,
        )
        client = arxiv.Client(delay_seconds=3.0, num_retries=3)
        results = []
        for r in client.results(search):
            published = r.published.strftime("%Y-%m-%d") if r.published else "unknown"
            results.append({
                "id": r.entry_id.split("/")[-1],
                "title": r.title.strip().replace("\n", " "),
                "authors": [a.name for a in r.authors][:5],
                "abstract": r.summary.strip().replace("\n", " "),
                "topic": topic,
                "url": r.entry_id,
                "published": published,
            })
        if not results:
            print(f"  WARNING: no results for '{topic}' — arXiv returned 0 papers.")
        else:
            print(f"  Got {len(results)} papers for '{topic}'.")
        return results
    except Exception as e:
        print(f"  ERROR fetching '{topic}': {type(e).__name__}: {e}")
        return []


def main():
    print(f"Building arXiv corpus — {PAPERS_PER_TOPIC} papers per topic")
    print("=" * 55)
    t_start = time.time()

    all_papers = []
    for topic, query in QUERIES.items():
        papers = fetch_topic(topic, query, PAPERS_PER_TOPIC)
        all_papers.extend(papers)
        time.sleep(1.0)  # extra courtesy delay between topics

    elapsed = time.time() - t_start
    print("=" * 55)

    if len(all_papers) < MIN_TOTAL_PAPERS:
        print(f"FAILED: only {len(all_papers)} papers collected "
              f"(need at least {MIN_TOTAL_PAPERS}).")
        print("Check your network connection and try again.")
        sys.exit(1)

    with open("papers.json", "w", encoding="utf-8") as f:
        json.dump(all_papers, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(all_papers)} papers to papers.json "
          f"(built in {elapsed:.1f}s)")

    # Show one sample from each topic for a quick quality check.
    print("\nSample paper per topic:")
    seen_topics = set()
    for p in all_papers:
        if p["topic"] in seen_topics:
            continue
        seen_topics.add(p["topic"])
        print(f"\n  [{p['topic']}] {p['id']}")
        print(f"    title:    {p['title'][:80]}")
        print(f"    authors:  {', '.join(p['authors'][:3])}")
        print(f"    abstract: {p['abstract'][:150]}...")


if __name__ == "__main__":
    main()
