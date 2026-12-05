
from agents import (
    build_reader_agent,
    build_search_agent,
    writer_chain,
    critic_chain
)


# =====================================================
# TOKEN / INPUT SIZE PROTECTION
# =====================================================

MAX_SEARCH_CHARS = 3500
MAX_SCRAPED_CHARS = 5500
MAX_CRITIC_CHARS = 9000


def limit_text(content, max_chars):
    """Limit text sent to LLM chains."""
    if not isinstance(content, str):
        content = str(content)

    content = content.strip()

    if len(content) > max_chars:
        return (
            content[:max_chars]
            + "\n\n[Content shortened to control model input size.]"
        )

    return content


# =====================================================
# 1. EXTRACT AGENT RESPONSE
# =====================================================

def get_content(response):

    if isinstance(response, dict):

        messages = response.get("messages", [])

        for message in reversed(messages):

            content = getattr(message, "content", None)

            if isinstance(content, str) and content.strip():
                return content

            if isinstance(content, list):

                text_parts = []

                for item in content:

                    if isinstance(item, dict):
                        text = item.get("text")

                        if text:
                            text_parts.append(text)

                if text_parts:
                    return "\n".join(text_parts)

        return str(response)

    return str(response)


# =====================================================
# 2. EXECUTE AGENT
# =====================================================

def run_agent(agent, prompt):

    response = agent.invoke({
        "messages": [
            ("user", prompt)
        ]
    })

    content = get_content(response)

    if not content or not content.strip():
        raise ValueError("Agent returned an empty response.")

    return content


# =====================================================
# 3. MAIN RESEARCH PIPELINE
# =====================================================

def run_research_pipeline(topic: str) -> dict:

    if not isinstance(topic, str) or not topic.strip():
        raise ValueError("Please enter a valid research topic.")

    topic = topic.strip()

    state = {
        "topic": topic,
        "search_results": "",
        "scraped_content": "",
        "report": "",
        "feedback": "",
        "error": None,
        "failed_stage": None,
        "status": "running"
    }

    # =================================================
    # STEP 1: SEARCH AGENT
    # =================================================

    try:

        print("\n" + "=" * 60)
        print("STEP 1 - SEARCH AGENT")
        print("=" * 60)

        search_agent = build_search_agent()

        search_prompt = f"""
Research the following topic:

{topic}

Requirements:

1. Find recent and reliable information.
2. Search multiple relevant sources.
3. Prefer official documentation, research papers,
   and trusted publications.
4. Include source URLs.
5. Explain important findings.
6. Never invent sources or facts.

Keep the response concise and focused.
"""

        state["search_results"] = run_agent(
            search_agent,
            search_prompt
        )

        print("\nSEARCH COMPLETED")

    except Exception as e:

        state["failed_stage"] = "Search Agent"
        state["error"] = str(e)
        state["status"] = "failed"

        print("\nSEARCH AGENT FAILED:", str(e))

        return state

    # =================================================
    # STEP 2: READER AGENT
    # =================================================

    try:

        print("\n" + "=" * 60)
        print("STEP 2 - READER AGENT")
        print("=" * 60)

        reader_agent = build_reader_agent()

        limited_search = limit_text(
            state["search_results"],
            MAX_SEARCH_CHARS
        )

        reader_prompt = f"""
You are a professional research reader.

Research Topic:
{topic}

Search Results:
{limited_search}

Tasks:

1. Identify the most relevant URLs.
2. Use the scrape_url tool to read relevant URLs.
3. Extract useful technical information.
4. Focus on facts and evidence.
5. Include original source URLs.
6. Never invent information.
7. If a URL fails, try another relevant URL.

Return a concise, structured research summary.
"""

        state["scraped_content"] = run_agent(
            reader_agent,
            reader_prompt
        )

        print("\nREADER AGENT COMPLETED")

    except Exception as e:

        state["failed_stage"] = "Reader Agent"
        state["error"] = str(e)

        print("\nREADER AGENT FAILED:", str(e))

        state["scraped_content"] = (
            "URL scraping was unsuccessful.\n\n"
            "Using available search results instead.\n\n"
            + state["search_results"]
        )

    # =================================================
    # STEP 3: WRITER CHAIN
    # =================================================

    try:

        print("\n" + "=" * 60)
        print("STEP 3 - WRITER CHAIN")
        print("=" * 60)

        # Limit both inputs before combining them.
        limited_search = limit_text(
            state["search_results"],
            MAX_SEARCH_CHARS
        )

        limited_scraped = limit_text(
            state["scraped_content"],
            MAX_SCRAPED_CHARS
        )

        research_combined = f"""
TOPIC:
{topic}

SEARCH RESULTS:
{limited_search}

DETAILED SCRAPED CONTENT:
{limited_scraped}

INSTRUCTIONS:
Create a detailed, accurate research report.
Use the provided evidence and preserve source URLs.
Do not invent references or findings.
Avoid repeating the same information.
"""

        print(
            "Writer input characters:",
            len(research_combined)
        )

        writer_result = writer_chain.invoke({
            "topic": topic,
            "research": research_combined
        })

        state["report"] = get_content(writer_result)

        if not state["report"].strip():
            raise ValueError("Writer generated an empty report.")

        print("\nWRITER CHAIN COMPLETED")

    except Exception as e:

        state["failed_stage"] = "Writer Chain"
        state["error"] = str(e)
        state["status"] = "failed"

        print("\nWRITER CHAIN FAILED:", str(e))

        return state

    # =================================================
    # STEP 4: CRITIC CHAIN
    # =================================================

    try:

        print("\n" + "=" * 60)
        print("STEP 4 - CRITIC CHAIN")
        print("=" * 60)

        limited_report = limit_text(
            state["report"],
            MAX_CRITIC_CHARS
        )

        critic_result = critic_chain.invoke({
            "report": limited_report
        })

        state["feedback"] = get_content(critic_result)

        print("\nCRITIC CHAIN COMPLETED")

    except Exception as e:

        state["failed_stage"] = "Critic Chain"
        state["error"] = str(e)

        print("\nCRITIC CHAIN FAILED:", str(e))

        state["feedback"] = (
            "Critic evaluation could not be completed.\n"
            f"Reason: {str(e)}"
        )

    # =================================================
    # STEP 5: PIPELINE COMPLETION
    # =================================================

    if state["error"]:
        state["status"] = "partial_success"
    else:
        state["status"] = "success"

    print("\n" + "=" * 60)
    print("RESEARCH PIPELINE FINISHED")
    print("STATUS:", state["status"])
    print("=" * 60)

    return state


# =====================================================
# 6. RUN DIRECTLY FROM TERMINAL
# =====================================================

if __name__ == "__main__":

    topic = input(
        "\nEnter a research topic: "
    ).strip()

    result = run_research_pipeline(topic)

    print("\n" + "=" * 60)
    print("RESEARCH PIPELINE RESULT")
    print("=" * 60)

    print("\nStatus:", result.get("status"))

    if result.get("error"):
        print("\nError:", result["error"])
        print("Failed stage:", result.get("failed_stage"))

    if result.get("report"):
        print("\nFINAL REPORT:\n")
        print(result["report"])

    if result.get("feedback"):
        print("\nCRITIC FEEDBACK:\n")
        print(result["feedback"])

    if result.get("status") == "success":
        print("\nResearch completed successfully!")

    elif result.get("status") == "partial_success":
        print("\nResearch completed with some errors.")

    else:
        print("\nResearch pipeline failed.")
