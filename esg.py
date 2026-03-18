"""
ESG Report Q&A agent: load a PDF sustainability report, embed with Chroma,
and answer questions via RAG (Gemini + LangChain).
"""
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.embeddings import Embeddings
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)


class RateLimitedGoogleEmbeddings(Embeddings):
    """Wraps Google embeddings to stay under free-tier limit (e.g. 100 requests/min)."""

    def __init__(self, batch_size: int = 90, wait_sec: float = 62.0, **kwargs):
        self._client = GoogleGenerativeAIEmbeddings(**kwargs)
        self._batch_size = batch_size
        self._wait_sec = wait_sec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        all_embeddings = []
        for i in range(0, len(texts), self._batch_size):
            if i > 0:
                print(f"   Rate limit: waiting {self._wait_sec:.0f}s before next batch...")
                time.sleep(self._wait_sec)
            batch = texts[i : i + self._batch_size]
            all_embeddings.extend(self._client.embed_documents(batch))
        return all_embeddings

    def embed_query(self, text: str) -> list[float]:
        return self._client.embed_query(text)

# Load .env from the same directory as this script (so it works from any CWD)
_env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=_env_path)

# Fix Windows: if .env was saved as "UTF-8 with BOM", the first variable name gets a BOM prefix
# and is not found by getenv; read GOOGLE_API_KEY from file as fallback
if not os.getenv("GOOGLE_API_KEY") and _env_path.exists():
    raw = _env_path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    text = raw.decode("utf-8", errors="ignore")
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            if k.strip().lstrip("\ufeff") == "GOOGLE_API_KEY" and v.strip():
                os.environ["GOOGLE_API_KEY"] = v.strip().strip('"').strip("'")
                break

# Default PDF path for your local machine
# For GitHub users: override via ESG_PDF_PATH or change this constant.
DEFAULT_PDF_PATH = "E:/2025-Microsoft-Environmental-Sustainability-Report.pdf"
CHROMA_PERSIST_DIR = "./chroma_esg_db"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
RETRIEVER_K = 10
# Free tier: 100 embed requests per minute; use smaller batch and wait between batches
EMBED_BATCH_SIZE = 90
EMBED_WAIT_SECONDS = 62


def build_esg_agent(pdf_path: str):
    """Build RAG chain over the given ESG report PDF."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    if not os.getenv("GOOGLE_API_KEY"):
        raise EnvironmentError(
            "GOOGLE_API_KEY not set. Please configure it in environment or .env file."
        )

    print("1) Loading ESG report...")
    loader = PyPDFLoader(str(path))
    documents = loader.load()

    if not documents:
        raise ValueError(
            "No text extracted from PDF. It may be scanned; OCR may be required."
        )

    print(f"   Loaded {len(documents)} pages.")

    print("2) Splitting documents...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"   Split into {len(chunks)} chunks.")

    print("3) Preparing Chroma vectorstore...")
    embeddings = RateLimitedGoogleEmbeddings(model="models/gemini-embedding-001")

    # If a persisted Chroma DB already exists, reuse it instead of re-embedding
    persist_path = Path(CHROMA_PERSIST_DIR)
    if persist_path.exists() and any(persist_path.iterdir()):
        print("   Found existing Chroma DB. Reusing persisted embeddings (no new embed calls).")
        vectorstore = Chroma(
            embedding_function=embeddings,
            persist_directory=CHROMA_PERSIST_DIR,
        )
    else:
        print("   No existing Chroma DB found. Generating embeddings and writing to Chroma (batched to respect rate limits)...")
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=CHROMA_PERSIST_DIR,
        )

    retriever = vectorstore.as_retriever(search_kwargs={"k": RETRIEVER_K})

    print("4) Initializing Gemini LLM...")
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0
    )

    prompt = ChatPromptTemplate.from_template("""
You are an ESG disclosure review assistant. Your audience may include governance and banking professionals; use cautious, precise language.

Use only the retrieved context below to answer the user's question. Do not invent facts.
Your assessment is based only on the excerpts provided—you have not seen the full report. Therefore:
- Prefer "Potential Gap" or "Unclear" over definitive "Gap Found" unless the context clearly and fully supports a gap.
- If the answer is not clearly supported by the context, say: "Based on the provided excerpts, there is insufficient information to assess this point."

Context:
{context}

Question:
{input}

Please answer in this exact format:
1. Compliance Status: Pass / Potential Gap / Unclear
2. Evidence from Document:
3. Suggested Mitigation (if applicable):
4. Confidence: High / Medium / Low
""")

    document_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, document_chain)

    return rag_chain


def print_source_pages(response: dict) -> None:
    """Print source file and page numbers for the retrieved context (by relevance, not document order)."""
    context_docs = response.get("context", [])
    pages = []
    for doc in context_docs:
        source = doc.metadata.get("source", "unknown_source")
        page = doc.metadata.get("page")
        if page is not None:
            pages.append((source, page + 1))

    unique_pages = list(dict.fromkeys(pages))
    n_chunks = len(context_docs)

    print("\n=== Source Pages ===")
    print(f"(Retrieved {n_chunks} chunks from the following pages, by relevance to the question.)")
    if unique_pages:
        for source, page in unique_pages:
            print(f"- {source}, page {page}")
    else:
        print("No page information found.")


# Demo questions for ESG disclosure review (run in order when executing the script)
DEMO_QUERIES = [
    "Does the company clearly disclose its Scope 1, Scope 2, and Scope 3 greenhouse gas emissions? Are there any potential disclosure gaps?",
    "Is board-level oversight of climate risk described?",
    "Are transition targets or mitigation actions disclosed?",
    "Is there disclosure on renewable energy or carbon neutrality targets?",
    "Does the report describe water use, waste, or other environmental metrics?",
]


if __name__ == "__main__":
    pdf_file = os.getenv("ESG_PDF_PATH", DEFAULT_PDF_PATH)
    agent = build_esg_agent(pdf_file)

    for i, query in enumerate(DEMO_QUERIES, 1):
        print("\n" + "=" * 60)
        print(f"5) Demo query {i}/{len(DEMO_QUERIES)}")
        print("=" * 60)
        print("Question:")
        print(query)

        response = agent.invoke({"input": query})

        print("\n=== Answer ===\n")
        print(response["answer"])
        print_source_pages(response)