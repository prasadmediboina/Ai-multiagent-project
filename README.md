# ResearchMind – Multi-Agent AI Research System

ResearchMind is an AI-powered multi-agent research platform that automates the process of researching topics, extracting information from web pages, generating structured reports, and reviewing the quality of generated content.

## Features

- **Search Agent:** Searches the web for relevant information using Tavily.
- **Reader Agent:** Extracts and processes content from web pages.
- **Writer Chain:** Generates structured research reports using Groq LLMs.
- **Critic Chain:** Reviews generated reports and provides feedback.
- **Report Export:** Download generated research reports.
- **Streamlit Interface:** Interactive user interface for conducting research.

## Architecture

User Research Topic → Search Agent → Reader Agent → Writer Chain → Critic Chain → Final Research Report

## Tech Stack

| Category | Technologies |
|---|---|
| Language | Python |
| LLM | Groq |
| AI Framework | LangChain |
| Search API | Tavily |
| Web Scraping | Requests, BeautifulSoup |
| Frontend | Streamlit |
| Environment | Python-dotenv |
| CI/CD | GitHub Actions |

## Project Structure

```text
Multi-Agent-AI-System/
├── .github/
│   └── workflows/
│       └── main.yml
├── app.py
├── agents.py
├── pipeline.py
├── tools.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/prasadmediboina/Multi-Agent-AI-System.git
cd Multi-Agent-AI-System
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

Never commit your `.env` file or expose your API keys.

### 5. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal, usually `http://localhost:8501`.

## GitHub Actions

The repository includes a GitHub Actions workflow to automate dependency installation, Python syntax checks, and secret configuration checks.

## Future Improvements

- Persistent research history
- Improved source credibility scoring
- More advanced multi-agent orchestration
- User authentication
- Cloud deployment
- Research report citations and references

## Author

**Prasad Mediboina**

GitHub: [@prasadmediboina](https://github.com/prasadmediboina)

LinkedIn: [Prasad Mediboina](https://www.linkedin.com/in/prasad-mediboina-23b598315/)

---

*Built as an AI engineering portfolio project to explore multi-agent systems, LLM applications, and automated research workflows.*
