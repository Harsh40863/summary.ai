import re
from .agents import generate_report, review_report
from .tools import web_search, scrape_url

try:
    from langsmith import traceable
except ImportError:
    def traceable(*args, **kwargs):
        def _wrap(fn):
            return fn
        return _wrap


@traceable(name="think.research_pipeline", run_type="chain")
def run_research_pipeline(topic: str) -> dict:
    state = {}

    # Use only the opening user question as the web search query (avoid dumping raw doc chunks into Tavily)
    search_query = topic.split("\n", 1)[0].strip()[:300]

    # Step 1: Search the web via Tavily
    state["search_results"] = web_search.invoke({"query": search_query})

    # Step 2: Scrape the top URL found in search results for deeper reading
    url_match = re.search(r"https?://\S+", state["search_results"] or "")
    if url_match:
        top_url = url_match.group(0).rstrip(").,;\"")
        state["scraped_result"] = scrape_url.invoke({"url": top_url})
    else:
        state["scraped_result"] = "No URL found to scrape."

    research_combined = (
        f"SEARCH RESULTS:\n{state['search_results']}\n\n"
        f"DETAILED SCRAPED CONTENT:\n\n{state['scraped_result']}\n\n"
    )

    # Step 3: Write the report via Google Gemini
    state["report"] = generate_report(topic=topic, research=research_combined)

    # Step 4: Critic review via Google Gemini (graceful fallback if free tier is transiently busy)
    try:
        state["feedback"] = review_report(topic=topic, report=state["report"])
    except Exception as e:
        state["feedback"] = f"Critic review skipped (AI service temporarily busy): {e}"
    return state


if __name__ == "__main__":
    topic = input("\nEnter a research topic: ")
    run_research_pipeline(topic)
