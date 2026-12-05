
import os
import requests

from dotenv import load_dotenv
from bs4 import BeautifulSoup
from tavily import TavilyClient
from langchain.tools import tool
from urllib.parse import urlparse


# =====================================================
# 1. LOAD ENVIRONMENT VARIABLES
# =====================================================

load_dotenv()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not TAVILY_API_KEY:
    raise ValueError("TAVILY_API_KEY is missing.")


# =====================================================
# 2. INITIALIZE TAVILY
# =====================================================

tavily = TavilyClient(api_key=TAVILY_API_KEY)


# =====================================================
# 3. CONFIGURATION
# =====================================================

HEADERS = {
    "User-Agent": "Mozilla/5.0 ResearchMind/1.0"
}

REQUEST_TIMEOUT = 10

MAX_CONTENT_LENGTH = 3500
MAX_SEARCH_RESULTS = 3
MAX_SEARCH_SNIPPET = 600


# =====================================================
# 4. URL VALIDATION
# =====================================================

def validate_url(url: str) -> bool:

    try:
        parsed = urlparse(url)

        return (
            parsed.scheme in ("http", "https")
            and bool(parsed.netloc)
            and not parsed.username
            and not parsed.password
        )

    except Exception:
        return False


# =====================================================
# TOOL 1: WEB SEARCH
# =====================================================

@tool
def web_search(query: str) -> str:
    """
    Search the web using Tavily.
    Returns three concise search results with source URLs.
    """

    try:

        if not query or not query.strip():
            return "Please provide a valid search query."

        results = tavily.search(
            query=query.strip(),
            max_results=MAX_SEARCH_RESULTS,
            search_depth="basic",
            include_answer=False
        )

        search_results = results.get("results", [])

        if not search_results:
            return "No relevant search results found."

        output = []

        for index, result in enumerate(search_results, start=1):

            title = result.get("title", "Unknown title")
            url = result.get("url", "")
            content = result.get("content", "")

            output.append(
                f"""
SOURCE {index}

Title: {title}

URL: {url}

Information:
{content[:MAX_SEARCH_SNIPPET]}
"""
            )

        return "\n".join(output)

    except Exception as e:

        return f"WEB SEARCH ERROR: {type(e).__name__}: {str(e)}"


# =====================================================
# TOOL 2: WEBPAGE SCRAPER
# =====================================================

@tool
def scrape_url(url: str) -> str:
    """
    Extract concise readable text from a webpage.
    """

    try:

        if not url or not validate_url(url):
            return "INVALID URL: Provide a valid HTTP or HTTPS URL."

        response = requests.get(
            url,
            headers=HEADERS,
            timeout=REQUEST_TIMEOUT,
            allow_redirects=True
        )

        response.raise_for_status()

        if not validate_url(response.url):
            return "Invalid redirect URL."

        content_type = response.headers.get(
            "Content-Type", ""
        ).lower()

        if (
            "text/html" not in content_type
            and "application/xhtml+xml" not in content_type
        ):
            return "Unsupported webpage content type."

        soup = BeautifulSoup(
            response.text,
            "html.parser"
        )

        title = (
            soup.title.get_text(strip=True)
            if soup.title
            else "Unknown title"
        )

        unwanted_tags = [
            "script", "style", "nav", "footer",
            "header", "noscript", "iframe",
            "svg", "form", "button"
        ]

        for tag in soup(unwanted_tags):
            tag.decompose()

        for element in soup.select(
            ".advertisement, .ads, .sidebar, "
            ".cookie-banner, .popup, .navigation"
        ):
            element.decompose()

        content = soup.get_text(
            separator=" ",
            strip=True
        )

        if not content:
            return "No readable content found."

        content = content[:MAX_CONTENT_LENGTH]

        return f"""
WEBPAGE RESEARCH

Title: {title}

Source URL: {response.url}

Content:
{content}
"""

    except requests.exceptions.Timeout:
        return "SCRAPING TIMEOUT: Website took too long."

    except requests.exceptions.HTTPError as e:
        return f"HTTP ERROR: {str(e)}"

    except requests.exceptions.RequestException as e:
        return f"REQUEST ERROR: {str(e)}"

    except Exception as e:
        return f"SCRAPING ERROR: {type(e).__name__}: {str(e)}"


# =====================================================
# 5. TEST TAVILY
# =====================================================

def test_tavily_connection():

    try:

        result = tavily.search(
            query="Artificial Intelligence developments",
            max_results=1
        )

        return {
            "success": True,
            "results_found": len(
                result.get("results", [])
            )
        }

    except Exception as e:

        return {
            "success": False,
            "error": str(e)
        }


# =====================================================
# 6. TEST SCRAPER
# =====================================================

def test_scraper():

    return scrape_url.invoke({
        "url": "https://example.com"
    })


# =====================================================
# END OF TOOLS.PY
# =====================================================
