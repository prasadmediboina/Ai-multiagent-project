
import os
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from tools import web_search, scrape_url


# =====================================================
# 1. LOAD ENVIRONMENT VARIABLES
# =====================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY is missing. "
        "Please check your .env file."
    )


# =====================================================
# 2. GROQ MODEL CONFIGURATION
# =====================================================

llm = ChatGroq(
    model=GROQ_MODEL,
    temperature=0,
    api_key=GROQ_API_KEY,
    max_retries=2,
    timeout=60
)


# =====================================================
# 3. SEARCH AGENT
# =====================================================

def build_search_agent():
    """
    Creates an AI Search Agent.

    Responsibilities:
    - Search for relevant information.
    - Find reliable sources.
    - Collect source URLs.
    - Summarize research findings.
    """

    return create_agent(
        model=llm,
        tools=[web_search]
    )


# =====================================================
# 4. READER AGENT
# =====================================================

def build_reader_agent():
    """
    Creates an AI Reader Agent.

    Responsibilities:
    - Read webpages.
    - Scrape relevant URLs.
    - Extract useful information.
    - Summarize detailed research.
    """

    return create_agent(
        model=llm,
        tools=[scrape_url]
    )


# =====================================================
# 5. WRITER CHAIN
# =====================================================

writer_prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
        You are an expert AI research writer.

        Your responsibility is to generate detailed,
        accurate, professional and well-structured
        research reports.

        Follow these rules:

        1. Use only the research information provided.
        2. Never invent facts, statistics or sources.
        3. Explain technical concepts clearly.
        4. Include important findings and evidence.
        5. Avoid unnecessary repetition.
        6. Mention limitations when information is missing.
        7. Maintain a professional research style.
        """
    ),

    (
        "human",
        """
        Write a detailed research report on the topic below.

        Topic:
        {topic}

        Research Gathered:
        {research}

        Follow this report structure:

        1. Introduction

        2. Key Findings
           - Finding 1
           - Finding 2
           - Finding 3
           - Additional findings when relevant

        3. Technical Analysis

        4. Conclusion

        5. Sources
           - List all source URLs available in the research.

        Requirements:

        - Provide at least three well-explained findings.
        - Be detailed, accurate and factual.
        - Explain technical concepts clearly.
        - Include supporting evidence.
        - Do not fabricate information.
        - Avoid unnecessary repetition.
        - Use professional formatting.
        """
    ),

])

writer_chain = (
    writer_prompt
    | llm
    | StrOutputParser()
)


# =====================================================
# 6. CRITIC CHAIN
# =====================================================

critic_prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
        You are a strict and constructive AI research critic.

        Your responsibility is to evaluate research reports.

        Carefully analyze:

        - Factual accuracy
        - Research depth
        - Quality of findings
        - Technical explanations
        - Structure and readability
        - Source quality

        Be honest, analytical and specific.

        Do not give unnecessarily high scores.
        Do not invent errors or unsupported claims.
        """
    ),

    (
        "human",
        """
        Review the research report below and evaluate it strictly.

        Research Report:
        {report}

        Evaluate the following:

        1. Factual accuracy
        2. Research depth
        3. Quality of findings
        4. Structure and readability
        5. Source quality
        6. Technical explanations

        Respond using this exact format:

        Score: X/10

        Strengths:
        - Point 1
        - Point 2

        Areas to Improve:
        - Point 1
        - Point 2

        One line verdict:
        [Your overall evaluation]
        """
    ),

])

critic_chain = (
    critic_prompt
    | llm
    | StrOutputParser()
)


# =====================================================
# 7. MODEL INFORMATION
# =====================================================

def get_model_info():
    """
    Returns the configured model information.
    """

    return {
        "provider": "Groq",
        "model": GROQ_MODEL,
        "temperature": 0
    }


# =====================================================
# 8. TEST MODEL CONNECTION
# =====================================================

def test_model_connection():
    """
    Tests whether the Groq model is responding.
    """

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
