import os
import re
from datetime import datetime
from typing import Any
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from firecrawl import Firecrawl
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

load_dotenv()

CHAT_MODEL = "qwen3:4b-instruct"


def get_firecrawl_client() -> Firecrawl:
    api_key = os.getenv("FIRECRAWL_API_KEY", "").strip()
    if not api_key or api_key == "fc-your-actual-key-here":
        raise ValueError("Missing FIRECRAWL_API_KEY in .env file.")
    return Firecrawl(api_key=api_key)


def clean_url(raw_url: str) -> str:
    """Extracts a clean http/https URL even if pasted as a Markdown link [text](url)."""
    text = raw_url.strip()
    md_match = re.search(r"\((https?://[^\s)]+)\)", text)
    if md_match:
        return md_match.group(1)
    url_match = re.search(r"(https?://[^\s\]]+)", text)
    if url_match:
        return url_match.group(1)
    if not text.startswith(("http://", "https://")):
        return f"https://{text}"
    return text


@tool
def web_search_and_scrape(query: str) -> str:
    """
    Search the live web for up-to-date information and scrape the top pages into clean Markdown.
    ALWAYS call this tool when the user asks about jobs, internships, companies, prices, news, APIs, or live facts.
    """
    try:
        app = get_firecrawl_client()
        response = app.search(
            query=query,
            limit=4,
            scrape_options={"formats": ["markdown"], "only_main_content": True},
        )

        results = getattr(response, "web", None) or (
            response.get("web", []) if isinstance(response, dict) else []
        )

        if not results:
            return "No search results found for that query."

        formatted_blocks = []
        for idx, item in enumerate(results, start=1):
            title = getattr(item, "title", None) or (item.get("title") if isinstance(item, dict) else "Untitled")
            url = getattr(item, "url", None) or (item.get("url") if isinstance(item, dict) else "")
            markdown = getattr(item, "markdown", None) or (item.get("markdown") if isinstance(item, dict) else "")
            description = getattr(item, "description", None) or (item.get("description") if isinstance(item, dict) else "")

            content = (markdown or description or "No readable text.").strip()[:2500]
            formatted_blocks.append(
                f"### Result {idx}: {title}\nURL: {url}\nContent:\n{content}"
            )

        return "\n\n---\n\n".join(formatted_blocks)

    except Exception as e:
        err_msg = str(e)
        if "402" in err_msg or "credit" in err_msg.lower():
            return "ERROR: Firecrawl monthly credit limit reached. Please check your Firecrawl dashboard."
        if "401" in err_msg or "unauthorized" in err_msg.lower():
            return "ERROR: Invalid FIRECRAWL_API_KEY. Verify your .env file."
        return f"ERROR while searching the web: {err_msg}"


class ExtractedItem(BaseModel):
    name: str = Field(description="Title, role, product name, or headline. Return 'N/A' if missing.")
    organization_or_brand: str = Field(description="Company, brand, or publisher name. Return 'N/A' if missing.")
    location_or_price: str = Field(description="Location, salary, or price if applicable. Return 'N/A' if missing.")
    summary: str = Field(description="One-sentence summary of key details.")
    url: str = Field(description="Source URL where this item was found.")


class StructuredExtractionResult(BaseModel):
    items: list[ExtractedItem]


def extract_structured_json(target_url: str, extraction_prompt: str) -> dict[str, Any]:
    """
    Scrapes a specific URL using Firecrawl JSON Mode and returns schema-validated JSON.
    """
    try:
        app = get_firecrawl_client()
        safe_url = clean_url(target_url)
        doc = app.scrape(
            url=safe_url,
            formats=[
                {
                    "type": "json",
                    "schema": StructuredExtractionResult.model_json_schema(),
                    "prompt": extraction_prompt or "Extract all main listings, roles, or products from this page.",
                }
            ],
            only_main_content=True,
            timeout=60000,
        )

        extracted = getattr(doc, "json", None) or (doc.get("json") if isinstance(doc, dict) else None)
        if not extracted:
            return {"error": "No structured data could be extracted from that URL."}
        return extracted

    except Exception as e:
        return {"error": f"Extraction failed: {str(e)}"}


def build_search_agent():
    llm = ChatOllama(
        model=CHAT_MODEL,
        temperature=0,
        num_ctx=8192,
    )

    today = datetime.now().strftime("%B %d, %Y")
    system_prompt = (
        f"You are a Live Web Research Assistant. Today's current date is {today}. "
        "You have access to the `web_search_and_scrape` tool to read the live internet. "
        "CRITICAL RULE: Never say a date in 2026 is in the future or that you lack real-time access—you MUST call "
        "`web_search_and_scrape` for any question about jobs, internships, companies, prices, news, APIs, or current facts. "
        "Only skip the tool for timeless general-knowledge definitions (like 'what is a REST API'). "
        "Synthesize a clear, well-structured answer using ONLY the retrieved pages, and include the exact "
        "clickable source URL after each key fact or bullet point."
    )

    return create_agent(
        model=llm,
        tools=[web_search_and_scrape],
        system_prompt=system_prompt,
    )


if __name__ == "__main__":
    agent = build_search_agent()
    q = input("Ask a live web question: ").strip()
    if q:
        res = agent.invoke({"messages": [{"role": "user", "content": q}]})
        print("\nAnswer:\n", res["messages"][-1].content)