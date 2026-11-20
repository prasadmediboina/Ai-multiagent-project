
from langchain.tools import tool
import requests
from bs4 import BeautifulSoup
from tavily import TavilyClient
import os
from dotenv import load_dotenv

load_dotenv()

# API configuration
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not TAVILY_API_KEY:
    raise ValueError("TAVILY_API_KEY is missing from your .env file")

tavily = TavilyClient(api_key=TAVILY_API_KEY)


# TOOL 1: WEB SEARCH
@tool
def web_search(query: str) -> str:
    """
    Search the web for recent and reliable information.
    Returns titles, URLs and snippets.
    """

    try:
        results = tavily.search(
            query=query,
            max_results=5
        )

        output = []

        for result in results.get("results", []):
            output.append(
                f"Title: {result.get('title', 'No title')}\n"
                f"URL: {result.get('url', 'No URL')}\n"
                f"Snippet: {result.get('content', '')[:500]}\n"
            )

        return "\n---\n".join(output) if output else "No search results found."

    except Exception as e:
        return f"Web search failed: {str(e)}"


# TOOL 2: URL SCRAPER
@tool
def scrape_url(url: str) -> str:
    """
    Scrape a webpage and return clean text content
    for deeper research.
    """

    try:
        response = requests.get(
            url,
            timeout=15,
            headers={"User-Agent": "Mozilla/5.0"}
        )

        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        for tag in soup([
            "script", "style", "nav",
            "footer", "header", "noscript"
        ]):
            tag.decompose()

        content = soup.get_text(
            separator=" ",
            strip=True
        )

        return content[:5000] if content else "No readable content found."

    except Exception as e:
        return f"Could not scrape URL: {str(e)}"
