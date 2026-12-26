import streamlit as st
from dotenv import load_dotenv

from src.research_assistant.graph import run_research

load_dotenv()
st.set_page_config(
    page_title="Multi-Agent Research Assistant",
    page_icon="🔬",
    layout="wide"
)
st.title("🔬 Multi-Agent Research Assistant")
st.markdown(
    """
    Research complex questions using a team of specialized AI agents.

    **Agents:** Planner · Researcher · Analyst · Fact Checker · Writer
    """
)
st.divider()
question = st.text_area(
    "Enter your research question:",
    placeholder=(
        "Analyze the challenges of renewable energy "
        "adoption in Germany..."
    ),
    height=130
)
if st.button("Start Research", type="primary"):
    if not question.strip():

        st.warning("Please enter a research question.")
    else:
        try:
            with st.spinner(
                "AI agents are working on your research..."
            ):
                result = run_research(question)
            st.success("Research completed!")
            st.subheader("Research Report")
            st.markdown(
                result["final_report"]
            )
            st.divider()
            st.subheader("Agent Execution Details")
            with st.expander("Research Plan"):
                for query in result["research_plan"]:
                    st.write(f"- {query}")
            with st.expander("Collected Sources"):
                for source in result["sources"]:
                    st.markdown(
                        f"**[{source['id']}] "
                        f"{source['title']}**"
                    )
                    st.write(source["url"])
                    st.caption(source["content"])
            with st.expander("Fact Checking"):
                verification = result["verification"]
                st.write(
                    "Supported:",
                    verification["supported"]
                )
                st.write("Concerns:")
                for concern in verification["concerns"]:
                    st.write(f"- {concern}")
            st.download_button(
                label="Download Research Report",
                data=result["final_report"],
                file_name="research_report.md",
                mime="text/markdown"
            )
        except Exception as error:
            st.error(
                f"Research failed: {error}"
            )