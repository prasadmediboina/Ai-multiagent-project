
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
    raise ValueError(
        "TAVILY_API_KEY is missing. "
        "Please check your .env file."
    )


# =====================================================
# 2. INITIALIZE TAVILY CLIENT
# =====================================================

tavily = TavilyClient(
    api_key=TAVILY_API_KEY
)


# =====================================================
# 3. REQUEST CONFIGURATION
# =====================================================

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 "
        "(KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

REQUEST_TIMEOUT = 20

MAX_CONTENT_LENGTH = 7000


# =====================================================
# 4. URL VALIDATION
# =====================================================

def validate_url(url: str) -> bool:
    """
    Validate HTTP and HTTPS URLs.
    """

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
    Search the internet using Tavily.

    Returns:
    - Page titles
    - Source URLs
    - Search result snippets
    """

    try:

        if not query or not query.strip():
            return "Please provide a valid search query."

        results = tavily.search(
            query=query.strip(),
            max_results=5,
            search_depth="advanced",
            include_answer=True
        )

        output = []

        # Include Tavily's generated answer when available
        answer = results.get("answer")

        if answer:
            output.append(
                f"SEARCH SUMMARY:\n{answer}"
            )

        # Extract individual search results
        search_results = results.get("results", [])

        if not search_results:
            return "No relevant search results found."

        output.append("\nSEARCH RESULTS:\n")

        for index, result in enumerate(
            search_results,
            start=1
        ):

            title = result.get(
                "title",
                "No title available"
            )

            url = result.get(
                "url",
                "No URL available"
            )

            content = result.get(
                "content",
                "No description available"
            )

            score = result.get("score")

            output.append(
                f"""
SOURCE {index}

Title:
{title}

URL:
{url}

Relevance Score:
{score if score is not None else "Not available"}

Information:
{content[:1000]}

----------------------------------------
"""
            )

        return "\n".join(output)

    except Exception as e:

        return (
            "WEB SEARCH ERROR: "
            f"{type(e).__name__}: {str(e)}"
        )


# =====================================================
# TOOL 2: URL SCRAPER
# =====================================================

@tool
def scrape_url(url: str) -> str:
    """
    Scrape a webpage and extract readable text.

    Input:
    A valid HTTP or HTTPS webpage URL.

    Returns:
    Clean webpage text and page metadata.
    """

    try:

        # Validate URL
        if not url or not validate_url(url):
            return (
                "INVALID URL: Please provide a valid "
                "HTTP or HTTPS webpage URL."
            )

        # Send HTTP request
        response = requests.get(
            url,
            headers=HEADERS,
            timeout=REQUEST_TIMEOUT,
            allow_redirects=True
        )

        response.raise_for_status()

        # Check final redirected URL
        if not validate_url(response.url):
            return "Scraping stopped because the redirect URL is invalid."

        # Check response type
        content_type = response.headers.get(
            "Content-Type",
            ""
        ).lower()

        if "text/html" not in content_type and "application/xhtml+xml" not in content_type:
            return (
                "UNSUPPORTED CONTENT TYPE: "
                "The URL did not return an HTML webpage."
            )

        # Parse HTML
        soup = BeautifulSoup(
            response.text,
            "html.parser"
        )

        # Extract page title
        title = (
            soup.title.get_text(strip=True)
            if soup.title
            else "No title available"
        )

        # Remove unwanted elements
        unwanted_tags = [
            "script",
            "style",
            "nav",
            "footer",
            "header",
            "noscript",
            "iframe",
            "svg",
            "form",
            "button"
        ]

        for tag in soup(unwanted_tags):
            tag.decompose()

        # Remove common unwanted sections
        for element in soup.select(
            ".advertisement, .ads, .sidebar, "
            ".cookie-banner, .popup, .navigation"
        ):
            element.decompose()

        # Extract readable text
        content = soup.get_text(
            separator=" ",
            strip=True
        )

        if not content:
            return "No readable content found on this webpage."

        # Limit response size
        content = content[:MAX_CONTENT_LENGTH]

        return f"""
WEBPAGE SCRAPING SUCCESSFUL

Title:
{title}

Source URL:
{response.url}

HTTP Status:
{response.status_code}

Extracted Content:
{content}
"""

    except requests.exceptions.Timeout:

        return (
            "SCRAPING TIMEOUT: "
            "The website took too long to respond."
        )

    except requests.exceptions.HTTPError as e:

        return (
            "HTTP ERROR: "
            f"{str(e)}"
        )

    except requests.exceptions.ConnectionError:

        return (
            "CONNECTION ERROR: "
            "Unable to connect to the website."
        )

    except requests.exceptions.RequestException as e:

        return (
            "REQUEST ERROR: "
            f"{str(e)}"
        )

    except Exception as e:

        return (
            "SCRAPING ERROR: "
            f"{type(e).__name__}: {str(e)}"
        )


# =====================================================
# 5. TEST TAVILY CONNECTION
# =====================================================

def test_tavily_connection():
    """
    Test whether Tavily API is working.
    """

    try:

        result = tavily.search(
            query="Artificial Intelligence latest developments",
            max_results=1
        )

        return {
            "success": True,
            "message": "Tavily connection successful.",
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
    """
    Test webpage scraping with a public webpage.
    """

    result = scrape_url.invoke({
        "url": "https://example.com"
    })

    return result


# =====================================================
# END OF TOOLS.PY
# =====================================================
