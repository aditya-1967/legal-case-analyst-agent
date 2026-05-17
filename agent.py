# agent.py
# main agent logic for processing documents and constructing the injury timeline

from __future__ import annotations
import argparse
import logging
import os
import sys
from pathlib import Path
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.ollama import OllamaProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.anthropic import AnthropicProvider
from models import InjuryTimeline
from retrieval import BM25Retriever
from mock import run_mock


# logging configuration
def setup_logging(log_file = "log.txt"):
    # sets up logging to both a file and the console with appropriate levels and formatting

    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)

    # file handler — captures DEBUG and above (everything)
    file_handler = logging.FileHandler(log_file, mode = "w", encoding = "utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    ))

    # console handler — only WARNING and above (keeps terminal clean)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.WARNING)
    console_handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logging.getLogger(__name__)


logger = setup_logging()


# constants for the agent
DOCS_DIR = Path(__file__).parent / "docs"

SYSTEM_PROMPT = """
You are a legal case analyst assistant for Fletchers Solicitors.

Your task is to answer questions about a personal injury case (Doe v. Bloggs)
by retrieving and synthesising information from the provided case documents.

RULES:
1. You MUST use the search_documents tool to retrieve relevant content before
   answering. Do not answer from general knowledge.
2. You MUST use the list_documents tool first to understand what documents are
   available, then search them to find relevant information.
3. You must use the read_document tool to get the full text of any document that 
   appears relevant based on search results, especially if the search result is truncated or only shows a snippet.
4. Every claim in your response MUST be grounded in content retrieved from
   the documents. If information is not present, state that explicitly.
5. Always cite the specific document filename(s) that support each part of
   your answer.
6. For timeline questions, retrieve information from ALL relevant documents —
   do not stop after the first search. Issue multiple searches with different
   queries to ensure comprehensive coverage.
7. If a document name appears in list_documents but your searches aren't returning 
   clear dates or names from it, you MUST use read_document to ensure no evidence is missed.
8. Be precise with dates, medical terminology, and factual details.
""".strip()

SYSTEM_PROMPT_SMALL = """
You are a legal case analyst. Answer questions about a personal injury case
using ONLY information retrieved from the case documents via the tools provided.

IMPORTANT STEPS — follow in order:
1. Call list_documents to see what documents exist.
2. Call search_documents several times with short specific queries.
   Search separately for: accident, hospital, GP, orthopaedic, physiotherapy, work, employer.
3. If a search result appears truncated or only returns a footer/signature, call
   read_document on that document to get the full content.
4. If a document name appears in list_documents but your searches aren't returning 
   clear dates or names from it, you MUST use read_document to ensure no evidence is missed.
5. Use only retrieved content to build your answer.
6. Cite the source_document for every timeline entry.
7. Call final_result with your structured answer.
""".strip()


# defining agent
def build_agent(model_name, small_model = False) -> Agent[BM25Retriever, InjuryTimeline]:
    """ Builds the agent with the specified language model and tools """

    logger.info(f"Building agent | model = {model_name} | small_model = {small_model}")

    # seleting the appropriate model provider based on the model name prefix
    if model_name.startswith("ollama:"):
        ollama_model = model_name.split("ollama:", 1)[1]
        base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        model = OpenAIChatModel(model_name = ollama_model, provider = OllamaProvider(base_url = base_url))
        logger.info(f"Selected Ollama provider | model = {ollama_model} | base_url = {base_url}")

    elif model_name.startswith("openai:"):
        openai_model = model_name.split("openai:", 1)[1]
        model = OpenAIChatModel(model_name = openai_model, provider = OpenAIProvider(api_key = os.getenv("OPENAI_API_KEY")))
        logger.info(f"Selected OpenAI provider | model = {openai_model}")

    elif model_name.startswith("anthropic:"):
        anthropic_model = model_name.split("anthropic:", 1)[1]
        model = AnthropicModel(anthropic_model, provider=AnthropicProvider(api_key = os.getenv("ANTHROPIC_API_KEY")))
        logger.info(f"Selected Anthropic provider | model = {anthropic_model}")
    
    else:
        model = model_name
        logger.info(f"Using custom model | model = {model_name}")

    
    if small_model:
        prompt = SYSTEM_PROMPT_SMALL
        default_top_k = 3
        max_top_k = 4
        chunk_word_limit = 200
        logger.info("Using SMALL MODEL config | top_k = 3 | max = 4 | chunk_limit = 250 words")

    else:
        prompt = SYSTEM_PROMPT
        default_top_k = 5
        max_top_k = 8
        chunk_word_limit = None
        logger.info("Using FULL MODEL config | top_k = 5 | max = 8 | no chunk truncation")


    agent: Agent[BM25Retriever, InjuryTimeline] = Agent(model, deps_type = BM25Retriever, output_type = InjuryTimeline, system_prompt = prompt, retries = 3)

    # tool for listing available documents
    @agent.tool
    def list_documents(context: RunContext[BM25Retriever]) -> str:
        """ Lists the available documents in the corpus for the agent to search """
        
        logger.info("Tool called: list_documents")
        documents = context.deps.list_documents()
        logger.info(f"list_documents: {documents}")

        return "Available documents:\n" + "\n".join(f"- {doc}" for doc in documents)
    

    # tool for searching documents with a query
    @agent.tool
    def search_documents(context: RunContext[BM25Retriever], query: str, top_k: int = default_top_k) -> str:
        """ Searches the documents for relevant information based on the query and returns the top matching passages with their source documents """

        logger.info(f"Tool called: search_documents | query = '{query}' | top_k = {top_k}")
        top_k = min(top_k, max_top_k)
        results = context.deps.search(query, top_k)

        if not results:
            logger.info(f"search_documents: No relevant information found for query: '{query}'")
            return "No relevant information found for query: " + query
        
        formatted = []
        for r in results:
            content = r["content"]

            # truncate chunks for small models to prevent context overflow
            if chunk_word_limit:
                content = " ".join(content.split()[:chunk_word_limit])

            formatted.append(f"[SOURCE: {r['document']}]\n{content}\n")
            logger.debug(f"  Result | doc = '{r['document']}' | score = {r['score']}")
        
        logger.info(f"search_documents | returned {len(results)} results for query = '{query}'")
        return "\n---\n".join(formatted)
    

    # tool for reading the full text of a document
    @agent.tool
    def read_document(context: RunContext[BM25Retriever], document_id: str) -> str:
        """ Reads the full text of a document by its ID and returns it to the agent """

        logger.info(f"Tool called: read_document | document_id = '{document_id}'")
        text = context.deps.get_document_text(document_id)

        if text is None:
            available_documents = context.deps.list_documents()
            logger.warning(f"read_document: Document with ID '{document_id}' not found. Available documents: {', '.join(available_documents)}")
            return f"Document with ID '{document_id}' not found. Available documents: {', '.join(available_documents)}"
        
        if chunk_word_limit:
            text = " ".join(text.split()[:chunk_word_limit * 6])
        
        logger.info(f"read_document | '{document_id}' returned | length = {len(text)} chars")
        return f"Full text of document '{document_id}':\n{text}"
    
    logger.info(f"Agent built with model '{model_name}' and tools: list_documents, search_documents, read_document")
    return agent


# main function
def main():
    parser = argparse.ArgumentParser(description = "Run the legal case analyst agent.")

    parser.add_argument("--question", type = str, default = "Summarise the claimant's injury timeline based on the medical evidence across all case documents.", help = "The question to ask the agent about the case.")
    parser.add_argument("--mock", action = "store_true", help = "Run the agent in mock mode without LLM, using BM25 retrieval results directly.")
    parser.add_argument("--model", type = str, default = "openai:gpt-4o", help = "PydanticAI model string (default: openai:gpt-4o). Examples: openai:gpt-4o, ollama:qwen2.5, ollama:mistral")
    parser.add_argument("--docs_dir", type = str, default = str(DOCS_DIR), help = "Directory containing the case documents (default: './docs').")
    parser.add_argument("--small-model", action = "store_true", help = "Enable small model mode — tighter retrieval limits and compact prompt")
    parser.add_argument("--no-save-chunks", action = "store_true", help = "Do not save the BM25 chunks to disk (for debugging)")
    args = parser.parse_args()

    logger.info(f"Starting agent | mock = {args.mock} | model = {args.model} | docs_dir = {args.docs_dir}")
    logger.info(f"Question: {args.question}")

    # initializing retriever
    try:
        retriever = BM25Retriever(args.docs_dir, save_chunks = not args.no_save_chunks)
        logger.info(f"Retriever initialised | {retriever}")
    except Exception as e:
        logger.error(f"Failed to initialise BM25Retriever: {e}")
        print(f"Error initializing BM25Retriever: {e}", file = sys.stderr)
        sys.exit(1)


    print(f"Tech Interview Solution - Legal Case Analyst Agent")
    print(f"Loaded: {retriever}")
    print(f"Mode: {'MOCK (no LLM)' if args.mock else args.model}")
    print(f"Docs: {args.docs_dir}")
    print(f"Question: {args.question}")


    # run agent
    if args.mock:
        result = run_mock(retriever, args.question)
    else:
        if args.model.startswith("openai:"):
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                logger.error("OPENAI_API_KEY environment variable not set")
                print("Error: OPENAI_API_KEY environment variable not set", file = sys.stderr)
                sys.exit(1)
        elif args.model.startswith("anthropic:"):
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                logger.error("ANTHROPIC_API_KEY environment variable not set")
                print("Error: ANTHROPIC_API_KEY environment variable not set", file = sys.stderr)
                sys.exit(1)


        logger.info(f"Running real agent | model = {args.model}")
        print(f"Using model: {args.model}\n")

        print("Building agent...")

        agent = build_agent(args.model, small_model = args.small_model)

        print(f"Running agent with question: {args.question}")

        run = agent.run_sync(args.question, deps = retriever)


        result = run.output
        logger.info("Agent run complete | result received from LLM")
    
    logger.info(f"Result | claimant = {result.claimant_name} | timeline_entries = {len(result.timeline)}")

    
    # output result
    print(f"Claimant: {result.claimant_name}")
    print(f"Incident Date: {result.incident_date}")
    print(f"\n{result.incident_summary}")

    print(f"INJURY & RECOVERY TIMELINE  ({len(result.timeline)} events)")

    for i, entry in enumerate(result.timeline, 1):
        print(f"\n[{i:02d}]  {entry.date}")
        print(f"Event: {entry.event}")
        print(f"Details: {entry.details}")
        print(f"Source: {entry.source_document}")
        if entry.symptoms:
            print(f"Symptoms: {entry.symptoms}")

    print(f"\n{result.prognosis}")

    print(f"DOCUMENTS CONSULTED")
    for doc in result.documents_used:
        print(f"• {doc}")

    if result.notes:
        print(f"\nNOTES & CAVEATS")
        print(f"\n{result.notes}")


    # output file
    output_path = Path("output.json")
    output_path.write_text(result.model_dump_json(indent = 4, ensure_ascii = False), encoding = "utf-8")
    logger.info(f"JSON output written to '{output_path}'")
    print(f"JSON output written to: {output_path}")
    print(f"Full log written to: log.txt")



if __name__ == "__main__":
    main()