
import os
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from tools import web_search, scrape_url


# ==========================================
# LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY is missing. Please check your .env file."
    )


# ==========================================
# MODEL SETUP - GROQ
# ==========================================

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    api_key=GROQ_API_KEY
)


# ==========================================
# 1. SEARCH AGENT
# ==========================================

def build_search_agent():
    return create_agent(
        model=llm,
        tools=[web_search]
    )


# ==========================================
# 2. READER AGENT
# ==========================================

def build_reader_agent():
    return create_agent(
        model=llm,
        tools=[scrape_url]
    )


# ==========================================
# 3. WRITER CHAIN
# ==========================================

writer_prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """You are an expert research writer.

        Write detailed, accurate, professional and
        well-structured research reports.

        Use only the information provided in the research.
        Do not invent facts, statistics or sources.
        """
    ),

    (
        "human",
        """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:

1. Introduction
2. Key Findings (minimum 3 well-explained points)
3. Conclusion
4. Sources (list all URLs found in the research)

Requirements:
- Be detailed and factual.
- Explain technical concepts clearly.
- Include important findings and evidence.
- Avoid unnecessary repetition.
- Maintain a professional research-report style.
"""
    ),

])

writer_chain = writer_prompt | llm | StrOutputParser()


# ==========================================
# 4. CRITIC CHAIN
# ==========================================

critic_prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """You are a sharp and constructive research critic.

        Evaluate research reports carefully.
        Be honest, analytical and specific.
        Check factual accuracy, clarity and completeness.
        """
    ),

    (
        "human",
        """Review the research report below and evaluate it strictly.

Report:
{report}

Evaluate:
- Factual accuracy
- Research depth
- Quality of findings
- Structure and readability
- Source quality

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
...
"""
    ),

])

critic_chain = critic_prompt | llm | StrOutputParser()
