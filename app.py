import json
import streamlit as st
from search_agent import build_search_agent, extract_structured_json

st.set_page_config(page_title="Live Web Search & Scraper Agent", page_icon="🌐", layout="wide")

st.title("🌐 Live Web Research & Structured Scraper Agent")
st.caption("Powered by Firecrawl + LangChain Tool Calling + Local Ollama (qwen3:4b-instruct)")

tab1, tab2 = st.tabs(["🔍 Live Web Q&A (Cited Search)", "📦 Structured JSON Extractor"])

with tab1:
    st.subheader("Ask anything about the live web")
    query = st.text_input(
        "Enter your research question:",
        placeholder="e.g., What are the latest AI engineering internships in Chennai in 2026?",
    )

    if st.button("Search & Answer", type="primary", key="btn_search"):
        if not query.strip():
            st.warning("Please enter a question first.")
        else:
            with st.spinner("Agent is searching the live web and reading top pages..."):
                agent = build_search_agent()
                result = agent.invoke({"messages": [{"role": "user", "content": query}]})
                messages = result["messages"]
                final_answer = messages[-1].content

                # Collect raw tool outputs to display verifiable source links below
                tool_outputs = [
                    m.content for m in messages if getattr(m, "type", "") == "tool"
                ]

            st.markdown("### Answer")
            st.markdown(final_answer)

            if tool_outputs:
                with st.expander("🔗 Raw Scraped Sources & URLs Used by Agent"):
                    for out in tool_outputs:
                        st.markdown(out)

with tab2:
    st.subheader("Turn any messy webpage into clean, schema-validated JSON")
    url = st.text_input("Target Webpage URL:", placeholder="https://example.com/jobs")
    instruction = st.text_input(
        "What should be extracted?",
        value="Extract all job roles, company names, locations, and links.",
    )

    if st.button("Extract JSON", type="primary", key="btn_json"):
        if not url.strip():
            st.warning("Please enter a valid URL.")
        else:
            with st.spinner("Scraping page and validating against Pydantic schema..."):
                data = extract_structured_json(url.strip(), instruction.strip())

            if "error" in data:
                st.error(data["error"])
            else:
                st.success("Structured extraction complete!")
                st.json(data)
                st.download_button(
                    label="⬇️ Download JSON",
                    data=json.dumps(data, indent=2),
                    file_name="extracted_data.json",
                    mime="application/json",
                )