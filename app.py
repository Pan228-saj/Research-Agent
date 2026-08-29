import streamlit as st
import time

from agents import (
    build_reader_agent,
    build_search_agent,
    writer_chain,
    critic_chain
)

st.set_page_config(
    page_title="ResearchMind",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 ResearchMind")
st.subheader("Multi-Agent AI Research System")

st.write(
    "Enter a research topic and let multiple AI agents "
    "search, read, write and review the research."
)

st.divider()

if "results" not in st.session_state:
    st.session_state.results = {}

if "running" not in st.session_state:
    st.session_state.running = False

if "done" not in st.session_state:
    st.session_state.done = False

topic = st.text_input(
    "📝 Enter Research Topic",
    placeholder="Example: Latest developments in AI Agents"
)

run_button = st.button(
    "🚀 Run Research Pipeline",
    type="primary",
    use_container_width=True
)

st.write("### 💡 Example Topics")

col1, col2, col3 = st.columns(3)

with col1:
    st.info("LLM Agents 2026")

with col2:
    st.info("CRISPR Gene Editing")

with col3:
    st.info("Fusion Energy Progress")

if run_button:
    if not topic.strip():
        st.warning("⚠️ Please enter a research topic first.")
    else:
        st.session_state.results = {}
        st.session_state.running = True
        st.session_state.done = False

        st.write("## 🔍 Step 1: Search Agent")

        with st.spinner("Search Agent is searching the web..."):
            search_agent = build_search_agent()

            search_result = search_agent.invoke({
                "messages": [
                    (
                        "user",
                        f"""
                        Find recent, reliable and detailed
                        information about:

                        {topic}
                        """
                    )
                ]
            })

            search_output = search_result["messages"][-1].content
            st.session_state.results["search"] = search_output

        st.success("✅ Search completed")

        st.write("## 📄 Step 2: Reader Agent")

        with st.spinner("Reader Agent is reading the best source..."):
            reader_agent = build_reader_agent()

            reader_result = reader_agent.invoke({
                "messages": [
                    (
                        "user",
                        f"""
                        Based on the following search results
                        about "{topic}", select the most
                        relevant URL and scrape it for
                        detailed information.

                        Search Results:

                        {search_output[:800]}
                        """
                    )
                ]
            })

            reader_output = reader_result["messages"][-1].content
            st.session_state.results["reader"] = reader_output

        st.success("✅ Reading and scraping completed")

        st.write("## ✍️ Step 3: Writer")

        with st.spinner("Writer is preparing the research report..."):
            research = f"""
            SEARCH RESULTS:

            {search_output}


            DETAILED SCRAPED CONTENT:

            {reader_output}
            """

            writer_output = writer_chain.invoke({
                "topic": topic,
                "research": research
            })

            st.session_state.results["writer"] = writer_output

        st.success("✅ Research report generated")

        st.write("## 🧐 Step 4: Critic")

        with st.spinner("Critic is reviewing the report..."):
            critic_output = critic_chain.invoke({
                "report": writer_output
            })

            st.session_state.results["critic"] = critic_output

        st.success("✅ Report review completed")

        st.session_state.running = False
        st.session_state.done = True

        st.balloons()

if st.session_state.results:
    st.divider()
    st.header("📊 Research Results")

    results = st.session_state.results

    if "search" in results:
        with st.expander("🔍 View Search Results"):
            st.write(results["search"])

    if "reader" in results:
        with st.expander("📄 View Scraped Content"):
            st.write(results["reader"])

    if "writer" in results:
        st.subheader("📝 Final Research Report")
        st.markdown(results["writer"])

        st.download_button(
            label="⬇️ Download Research Report",
            data=results["writer"],
            file_name=f"research_report_{int(time.time())}.md",
            mime="text/markdown",
            use_container_width=True
        )

    if "critic" in results:
        st.subheader("🧐 Critic Feedback")
        st.info(results["critic"])

st.divider()

st.caption(
    "ResearchMind | Multi-Agent AI Research System | Built with Streamlit"
)
