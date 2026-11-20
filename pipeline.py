
from agents import (
    build_reader_agent,
    build_search_agent,
    writer_chain,
    critic_chain
)


def get_content(response):
    """Safely extract content from an agent response."""
    if isinstance(response, dict):
        messages = response.get("messages", [])
        if messages:
            return messages[-1].content

    return str(response)


def run_research_pipeline(topic: str) -> dict:

    if not topic or not topic.strip():
        raise ValueError("Please enter a valid research topic.")

    state = {}

    try:
        # STEP 1: SEARCH AGENT
        print("\n" + "=" * 50)
        print("STEP 1 - Search Agent is working...")
        print("=" * 50)

        search_agent = build_search_agent()

        search_result = search_agent.invoke({
            "messages": [
                ("user",
                 f"Find recent, reliable and detailed information about: {topic}")
            ]
        })

        state["search_results"] = get_content(search_result)

        print("\nSearch Results:\n", state["search_results"])

        # STEP 2: READER AGENT
        print("\n" + "=" * 50)
        print("STEP 2 - Reader Agent is scraping top resources...")
        print("=" * 50)

        reader_agent = build_reader_agent()

        reader_result = reader_agent.invoke({
            "messages": [
                ("user",
                 f"Based on the following search results about '{topic}', "
                 f"select the most relevant URLs and scrape them "
                 f"for detailed information.\n\n"
                 f"Search Results:\n{state['search_results'][:8000]}")
            ]
        })

        state["scraped_content"] = get_content(reader_result)

        print("\nScraped Content:\n", state["scraped_content"])

        # STEP 3: WRITER CHAIN
        print("\n" + "=" * 50)
        print("STEP 3 - Writer is drafting the report...")
        print("=" * 50)

        research_combined = (
            f"SEARCH RESULTS:\n{state['search_results']}\n\n"
            f"DETAILED SCRAPED CONTENT:\n{state['scraped_content']}"
        )

        writer_result = writer_chain.invoke({
            "topic": topic,
            "research": research_combined
        })

        state["report"] = get_content(writer_result)

        print("\nFinal Research Report:\n", state["report"])

        # STEP 4: CRITIC CHAIN
        print("\n" + "=" * 50)
        print("STEP 4 - Critic is reviewing the report...")
        print("=" * 50)

        critic_result = critic_chain.invoke({
            "report": state["report"]
        })

        state["feedback"] = get_content(critic_result)

        print("\nCritic Feedback:\n", state["feedback"])

        print("\n" + "=" * 50)
        print("RESEARCH PIPELINE COMPLETED SUCCESSFULLY")
        print("=" * 50)

        return state

    except Exception as e:
        print(f"\nResearch pipeline failed: {e}")
        state["error"] = str(e)
        return state


if __name__ == "__main__":

    topic = input("\nEnter a research topic: ").strip()

    result = run_research_pipeline(topic)

    if "error" not in result:
        print("\nResearch completed successfully!")
    else:
        print("\nResearch failed. Check the error above.")
