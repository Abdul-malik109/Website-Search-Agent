# Live Web Search & Structured Scraper Agent

An AI research agent built with **LangChain**, **Firecrawl**, **Ollama (`qwen3:4b-instruct`)**, and **Streamlit** that searches the live web, scrapes pages into clean Markdown, synthesizes cited answers, and extracts schema-validated JSON from unstructured webpages.

## Features

* **Autonomous Tool Calling:** The local `qwen3:4b-instruct` agent decides automatically when a question requires live internet search versus answering from general knowledge—saving API credits on static queries.
* **Cited Live Web Q&A:** Searches the top web results and scrapes clean Markdown content in a single Firecrawl call (`web_search_and_scrape`), returning structured answers with verifiable source URLs and raw scraped context inspection.
* **Schema-Validated JSON Extraction:** Uses Pydantic schemas (`ExtractedItem`, `StructuredExtractionResult`) and Firecrawl JSON Mode (`extract_structured_json`) to turn messy webpages (e.g., Hacker News, product catalogs) into clean, downloadable JSON datasets.
* **Resilient Input & Error Handling:** Sanitizes pasted Markdown links (`[url](url)`), trims long scraped pages to stay within the 8,192-token context window, and catches invalid API keys (`401`) or credit limits (`402`) gracefully.

## Project Structure

```text
Website Search Agent/
├── .env                 # Holds FIRECRAWL_API_KEY (excluded from Git)
├── .gitignore           # Ignores .env, venv/, and __pycache__/
├── requirements.txt     # Python dependencies
├── search_agent.py      # LangChain agent, Firecrawl search tool & Pydantic JSON extractor
├── app.py               # Two-tab Streamlit web interface
└── README.md