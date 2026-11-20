
import streamlit as st
import time
import html
import traceback

from agents import (
    build_reader_agent,
    build_search_agent,
    writer_chain,
    critic_chain,
)

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="ResearchMind | AI Research Agent",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    color: #e8e4dc;
}

.stApp {
    background: #0a0a0f;
    background-image:
        radial-gradient(ellipse 80% 50% at 20% -10%, rgba(255,140,50,0.12), transparent 60%),
        radial-gradient(ellipse 60% 40% at 80% 110%, rgba(255,80,30,0.08), transparent 55%);
}

#MainMenu, footer, header {
    visibility: hidden;
}

.block-container {
    padding: 2rem 3rem 4rem;
    max-width: 1200px;
}

.hero {
    text-align: center;
    padding: 3.5rem 0 2.5rem;
}

.hero-eyebrow {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.25em;
    text-transform: uppercase;
    color: #ff8c32;
    margin-bottom: 1rem;
}

.hero h1 {
    font-family: 'Syne', sans-serif;
    font-size: clamp(2.8rem, 6vw, 5rem);
    font-weight: 800;
    line-height: 1;
    color: #f0ebe0;
    margin-bottom: 1rem;
}

.hero h1 span {
    color: #ff8c32;
}

.hero-sub {
    font-size: 1.05rem;
    color: #a09890;
    max-width: 520px;
    margin: auto;
    line-height: 1.65;
}

.divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(255,140,50,0.3), transparent);
    margin: 2rem 0;
}

.input-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,140,50,0.15);
    border-radius: 16px;
    padding: 2rem;
    margin-bottom: 2rem;
}

.stTextInput input {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,140,50,0.25) !important;
    border-radius: 10px !important;
    color: #f0ebe0 !important;
}

.stTextInput label {
    color: #ff8c32 !important;
    font-family: 'DM Mono', monospace !important;
}

.stButton button {
    background: linear-gradient(135deg, #ff8c32, #ff5a1a) !important;
    color: #0a0a0f !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.7rem 2rem !important;
    box-shadow: 0 4px 20px rgba(255,140,50,0.3);
}

.step-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    padding: 1.5rem;
    margin-bottom: 1rem;
}

.step-card.active {
    border-color: rgba(255,140,50,0.5);
    background: rgba(255,140,50,0.04);
}

.step-card.done {
    border-color: rgba(80,200,120,0.3);
    background: rgba(80,200,120,0.03);
}

.step-header {
    display: flex;
    align-items: center;
    gap: 0.8rem;
}

.step-num {
    color: #ff8c32;
    font-family: 'DM Mono', monospace;
}

.step-title {
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    color: #f0ebe0;
}

.step-status {
    margin-left: auto;
    font-family: 'DM Mono', monospace;
    font-size: 0.68rem;
}

.status-waiting { color: #777; }
.status-running { color: #ff8c32; }
.status-done { color: #50c878; }

.section-heading {
    font-family: 'Syne', sans-serif;
    font-size: 1.3rem;
    font-weight: 700;
    margin: 2rem 0 1rem;
    color: #f0ebe0;
}

.result-panel {
    background: rgba(255,255,255,0.025);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    padding: 1.5rem;
    margin: 1rem 0;
}

.panel-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin-bottom: 1rem;
}

.orange { color: #ff8c32; }
.green { color: #50c878; }

.report-panel {
    background: rgba(255,255,255,0.025);
    border: 1px solid rgba(255,140,50,0.2);
    border-radius: 16px;
    padding: 2rem;
    margin-top: 1rem;
}

.feedback-panel {
    background: rgba(255,255,255,0.025);
    border: 1px solid rgba(80,200,120,0.2);
    border-radius: 16px;
    padding: 2rem;
    margin-top: 1rem;
}

.stSpinner > div {
    color: #ff8c32 !important;
}

.notice {
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    color: #605850;
    text-align: center;
    margin-top: 3rem;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def step_card(num, title, state, description=""):
    status_map = {
        "waiting": ("WAITING", "status-waiting"),
        "running": ("● RUNNING", "status-running"),
        "done": ("✓ DONE", "status-done"),
    }

    label, css_class = status_map[state]

    card_class = {
        "waiting": "",
        "running": "active",
        "done": "done",
    }[state]

    st.markdown(f"""
    <div class="step-card {card_class}">
        <div class="step-header">
            <span class="step-num">{num}</span>
            <span class="step-title">{title}</span>
            <span class="step-status {css_class}">{label}</span>
        </div>
        <div style="font-size:0.82rem;color:#a09890;margin-top:0.5rem;">
            {description}
        </div>
    </div>
    """, unsafe_allow_html=True)


def get_message_content(response):
    """Extract text from LangChain agent responses."""

    if isinstance(response, str):
        return response

    if isinstance(response, dict):
        if "messages" in response and response["messages"]:
            message = response["messages"][-1]
            return getattr(message, "content", str(message))

        if "output" in response:
            return str(response["output"])

    if hasattr(response, "content"):
        return response.content

    return str(response)


def get_chain_output(response):
    """Normalize LangChain chain output into a string."""

    if isinstance(response, str):
        return response

    if isinstance(response, dict):
        for key in ("text", "output", "answer"):
            if key in response:
                return str(response[key])

    return str(response)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "results" not in st.session_state:
    st.session_state.results = {}

if "running" not in st.session_state:
    st.session_state.running = False

if "done" not in st.session_state:
    st.session_state.done = False

if "error" not in st.session_state:
    st.session_state.error = None


# --------------------------------------------------
# HERO SECTION
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <div class="hero-eyebrow">Multi-Agent AI System | Powered by Groq</div>
    <h1>Research<span>Mind</span></h1>
    <p class="hero-sub">
        Four specialized AI agents collaborate — searching, scraping,
        writing, and critiquing — to deliver a polished research report
        on any topic.
    </p>
</div>
<div class="divider"></div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# INPUT SECTION
# --------------------------------------------------

col_input, col_spacer, col_pipeline = st.columns([5, 0.5, 4])

with col_input:

    st.markdown('<div class="input-card">', unsafe_allow_html=True)

    topic = st.text_input(
        "Research Topic",
        placeholder="e.g. Latest AI agent developments",
        key="topic_input",
    )

    run_btn = st.button(
        "⚡ Run Research Pipeline",
        use_container_width=True,
    )

    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown(
        "**Try these topics:**  LLM Agents | CRISPR Gene Editing | Fusion Energy"
    )


# --------------------------------------------------
# PIPELINE STATUS
# --------------------------------------------------

with col_pipeline:

    st.markdown(
        '<div class="section-heading">Pipeline</div>',
        unsafe_allow_html=True,
    )

    results = st.session_state.results

    steps = [
        ("search", "01", "Search Agent", "Gathers recent web information"),
        ("reader", "02", "Reader Agent", "Scrapes and extracts content"),
        ("writer", "03", "Writer Chain", "Creates the research report"),
        ("critic", "04", "Critic Chain", "Reviews and scores the report"),
    ]

    for key, number, title, description in steps:

        if key in results:
            state = "done"
        elif st.session_state.running and not any(
            previous not in results
            for previous, *_ in steps[:steps.index(
                (key, number, title, description)
            )]
        ):
            state = "running"
        else:
            state = "waiting"

        step_card(number, title, state, description)


# --------------------------------------------------
# START PIPELINE
# --------------------------------------------------

if run_btn:

    if not topic.strip():

        st.warning("Please enter a research topic first.")

    else:

        st.session_state.results = {}
        st.session_state.running = True
        st.session_state.done = False
        st.session_state.error = None

        st.rerun()


# --------------------------------------------------
# EXECUTE FOUR AI AGENTS
# --------------------------------------------------

if st.session_state.running and not st.session_state.done:

    topic_val = st.session_state.topic_input.strip()

    results = st.session_state.results

    try:

        # STEP 1: SEARCH AGENT

        if "search" not in results:

            with st.spinner("🔍 Groq Search Agent is working..."):

                search_agent = build_search_agent()

                search_response = search_agent.invoke({
                    "messages": [
                        (
                            "user",
                            f"Find recent, reliable and detailed information "
                            f"about: {topic_val}"
                        )
                    ]
                })

                results["search"] = get_message_content(search_response)

                st.session_state.results = results


        # STEP 2: READER AGENT

        if "reader" not in results:

            with st.spinner("📄 Reader Agent is scraping resources..."):

                reader_agent = build_reader_agent()

                reader_response = reader_agent.invoke({
                    "messages": [
                        (
                            "user",
                            f"Based on the following search results about "
                            f"'{topic_val}', select the most relevant URL "
                            f"and scrape it for detailed information.\n\n"
                            f"Search Results:\n{results['search'][:8000]}"
                        )
                    ]
                })

                results["reader"] = get_message_content(reader_response)

                st.session_state.results = results


        # STEP 3: WRITER CHAIN

        if "writer" not in results:

            with st.spinner("✍️ Groq Writer is preparing your report..."):

                research_combined = (
                    f"SEARCH RESULTS:\n{results['search']}\n\n"
                    f"DETAILED SCRAPED CONTENT:\n{results['reader']}"
                )

                writer_response = writer_chain.invoke({
                    "topic": topic_val,
                    "research": research_combined,
                })

                results["writer"] = get_chain_output(writer_response)

                st.session_state.results = results


        # STEP 4: CRITIC CHAIN

        if "critic" not in results:

            with st.spinner("🧐 Critic Agent is reviewing your report..."):

                critic_response = critic_chain.invoke({
                    "report": results["writer"]
                })

                results["critic"] = get_chain_output(critic_response)

                st.session_state.results = results


        st.session_state.running = False
        st.session_state.done = True

        st.rerun()


    except Exception as e:

        st.session_state.running = False
        st.session_state.error = str(e)

        st.error("An error occurred while running the research pipeline.")

        with st.expander("View technical error"):
            st.code(traceback.format_exc())


# --------------------------------------------------
# ERROR DISPLAY
# --------------------------------------------------

if st.session_state.error:

    st.error(f"Pipeline error: {st.session_state.error}")


# --------------------------------------------------
# RESULTS DISPLAY
# --------------------------------------------------

results = st.session_state.results

if results:

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">Research Results</div>',
        unsafe_allow_html=True,
    )

    # SEARCH RESULTS

    if "search" in results:

        with st.expander("🔍 Search Results", expanded=False):

            st.markdown(results["search"])


    # READER RESULTS

    if "reader" in results:

        with st.expander("📄 Scraped Content", expanded=False):

            st.markdown(results["reader"])


    # FINAL REPORT

    if "writer" in results:

        st.markdown("""
        <div class="report-panel">
            <div class="panel-label orange">
                📝 FINAL RESEARCH REPORT
            </div>
        """, unsafe_allow_html=True)

        st.markdown(results["writer"])

        st.markdown("</div>", unsafe_allow_html=True)

        st.download_button(
            label="⬇ Download Research Report",
            data=results["writer"],
            file_name=f"research_report_{int(time.time())}.md",
            mime="text/markdown",
            use_container_width=True,
        )


    # CRITIC FEEDBACK

    if "critic" in results:

        st.markdown("""
        <div class="feedback-panel">
            <div class="panel-label green">
                🧐 CRITIC FEEDBACK
            </div>
        """, unsafe_allow_html=True)

        st.markdown(results["critic"])

        st.markdown("</div>", unsafe_allow_html=True)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="notice">
    ResearchMind | Powered by Groq + LangChain Multi-Agent Pipeline
    | Built with Streamlit
</div>
""", unsafe_allow_html=True)
