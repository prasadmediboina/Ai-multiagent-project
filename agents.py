
import os
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

from tools import web_search, scrape_url


# =====================================================
# 1. ENVIRONMENT CONFIGURATION
# =====================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing. Check your environment variables.")


# =====================================================
# 2. GROQ MODEL CONFIGURATION
# =====================================================

llm = ChatGroq(
    model=GROQ_MODEL,
    temperature=0,
    api_key=GROQ_API_KEY,
    max_tokens=1000,
    max_retries=2,
    timeout=60
)


# =====================================================
# 3. TEXT LIMIT HELPER
# =====================================================

def limit_text(value, max_chars):
    """Limit input text to reduce prompt token usage."""

    if value is None:
        return ""

    if not isinstance(value, str):
        value = str(value)

    if len(value) > max_chars:
        return value[:max_chars] + "\n\n[Content shortened to control token usage.]"

    return value


# =====================================================
# 4. SEARCH AGENT
# =====================================================

def build_search_agent():

    return create_agent(
        model=llm,
        tools=[web_search]
    )


# =====================================================
# 5. READER AGENT
# =====================================================

def build_reader_agent():

    return create_agent(
        model=llm,
        tools=[scrape_url]
    )


# =====================================================
# 6. WRITER CHAIN
# =====================================================

writer_prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
You are a professional AI research writer.

Rules:
- Use only the supplied research.
- Never invent facts, statistics, or sources.
- Explain technical concepts clearly.
- Avoid repetition.
- Mention limitations when evidence is insufficient.
- Write in a professional and structured style.
"""
    ),

    (
        "human",
        """
Write a research report about:

TOPIC:
{topic}

RESEARCH:
{research}

Use this structure:

1. Introduction
2. Key Findings (at least three)
3. Technical Analysis
4. Conclusion
5. Sources (include available URLs)

Keep the report informative, factual, and concise.
Do not fabricate sources or unsupported claims.
"""
    )

])


def prepare_writer_input(inputs):
    """Reduce research input before calling the LLM."""

    return {
        "topic": limit_text(inputs.get("topic", ""), 500),
        "research": limit_text(inputs.get("research", ""), 10000)
    }


writer_chain = (
    RunnableLambda(prepare_writer_input)
    | writer_prompt
    | llm
    | StrOutputParser()
)


# =====================================================
# 7. CRITIC CHAIN
# =====================================================

critic_prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
You are a strict AI research critic.

Evaluate:
- Factual accuracy
- Research depth
- Quality of findings
- Technical explanations
- Structure and readability
- Source quality

Be honest and specific.
Do not invent errors or unsupported claims.
"""
    ),

    (
        "human",
        """
Evaluate this research report:

{report}

Use exactly this format:

Score: X/10

Strengths:
- Point 1
- Point 2

Areas to Improve:
- Point 1
- Point 2

One line verdict:
[Overall evaluation]
"""
    )

])


def prepare_critic_input(inputs):
    """Reduce report size before critic evaluation."""

    return {
        "report": limit_text(inputs.get("report", ""), 7000)
    }


critic_chain = (
    RunnableLambda(prepare_critic_input)
    | critic_prompt
    | llm
    | StrOutputParser()
)


# =====================================================
# 8. MODEL INFORMATION
# =====================================================

def get_model_info():

    return {
        "provider": "Groq",
        "model": GROQ_MODEL,
        "temperature": 0,
        "max_tokens": 1000
    }


# =====================================================
# 9. TEST MODEL CONNECTION
# =====================================================

def test_model_connection():

    try:

        response = llm.invoke(
            "Reply with: ResearchMind AI model connection successful."
        )

        return {
            "success": True,
            "message": response.content
        }

    except Exception as e:

        return {
            "success": False,
            "error": str(e)
        }


# =====================================================
# END OF AGENTS.PY
# =====================================================
