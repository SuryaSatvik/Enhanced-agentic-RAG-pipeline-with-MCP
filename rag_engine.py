"""
rag_engine.py — RAG pipeline using ChromaDB + Ollama
Loads company policy PDFs, embeds them, and retrieves relevant chunks for queries.
"""

import os
import hashlib
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, OllamaLLM

BASE_DIR = Path(__file__).parent
POLICY_DIR = BASE_DIR  # PDFs are in the same folder
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "company_policies"

# Ollama models — change if you use different local models
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2"  # or "llama3", "mistral", etc.

# Design / spec documents that sit in the project folder but are NOT company HR
# policy. They must never be indexed into the answer corpus — otherwise the
# assistant retrieves the architecture spec's own example text (planning
# scaffolding, "grade M3", carry-forward exemplars) and surfaces it as an
# answer. Add any future design/readme PDFs here.
EXCLUDED_PDFS = {"Agentic_RAG_Architecture.pdf"}


def _policy_pdfs() -> list[Path]:
    """Only genuine HR policy PDFs — spec/design docs are filtered out."""
    return [p for p in sorted(POLICY_DIR.glob("*.pdf"))
            if p.name not in EXCLUDED_PDFS]


def _get_pdf_hash() -> str:
    """Hash of the indexed policy PDFs to detect if re-indexing is needed.
    Computed over the *filtered* set, so changing EXCLUDED_PDFS forces a
    rebuild that drops the now-excluded document's chunks."""
    h = hashlib.md5()
    for pdf in _policy_pdfs():
        h.update(pdf.read_bytes())
    return h.hexdigest()


def _hash_file() -> Path:
    return CHROMA_DIR / "pdf_hash.txt"


def build_vector_store(force: bool = False) -> chromadb.Collection:
    """
    Load PDFs, chunk, embed, and store in ChromaDB.
    Skips re-indexing if PDFs haven't changed (unless force=True).
    """
    CHROMA_DIR.mkdir(exist_ok=True)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    embedder = OllamaEmbeddings(model=EMBED_MODEL)

    current_hash = _get_pdf_hash()
    stored_hash = _hash_file().read_text().strip() if _hash_file().exists() else ""

    # Check if collection already exists and is up to date
    existing_collections = [c.name for c in client.list_collections()]
    if not force and stored_hash == current_hash and COLLECTION_NAME in existing_collections:
        print("✅ ChromaDB collection is up to date — skipping re-indexing.")
        return client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=_chroma_embedding_fn(embedder),
        )

    # Delete old collection if exists
    if COLLECTION_NAME in existing_collections:
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=_chroma_embedding_fn(embedder),
    )

    pdf_files = _policy_pdfs()
    if not pdf_files:
        print("⚠️  No PDF files found in", POLICY_DIR)
        return collection

    print(f"📄 Indexing {len(pdf_files)} policy PDFs...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)

    docs, ids, metadatas = [], [], []
    for pdf_path in pdf_files:
        try:
            loader = PyPDFLoader(str(pdf_path))
            pages = loader.load()
            chunks = splitter.split_documents(pages)
            for i, chunk in enumerate(chunks):
                uid = f"{pdf_path.stem}_{i}"
                docs.append(chunk.page_content)
                ids.append(uid)
                metadatas.append({
                    "source": pdf_path.name,
                    "page": chunk.metadata.get("page", 0),
                })
        except Exception as e:
            print(f"  ⚠️  Could not load {pdf_path.name}: {e}")

    if docs:
        # Insert in batches of 100
        batch_size = 100
        for start in range(0, len(docs), batch_size):
            collection.add(
                documents=docs[start:start + batch_size],
                ids=ids[start:start + batch_size],
                metadatas=metadatas[start:start + batch_size],
            )
        print(f"✅ Indexed {len(docs)} chunks into ChromaDB.")

    # Save hash so we skip re-indexing next time
    _hash_file().write_text(current_hash)
    return collection


def _chroma_embedding_fn(embedder: OllamaEmbeddings):
    """Wrap LangChain embedder into ChromaDB's EmbeddingFunction interface."""
    class _Fn(chromadb.EmbeddingFunction):
        def __call__(self, input):  # noqa: A002
            return embedder.embed_documents(input)
    return _Fn()


def retrieve_policy_context(collection: chromadb.Collection, query: str, n_results: int = 5) -> str:
    """Retrieve the most relevant policy chunks for a query."""
    results = collection.query(query_texts=[query], n_results=n_results)
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]

    if not docs:
        return "No relevant policy information found."

    parts = []
    for doc, meta in zip(docs, metas):
        source = meta.get("source", "Unknown")
        page = meta.get("page", "?")
        parts.append(f"[Source: {source}, Page: {page}]\n{doc}")

    return "\n\n---\n\n".join(parts)


def get_llm() -> OllamaLLM:
    return OllamaLLM(model=LLM_MODEL, temperature=0.3)


def build_prompt(employee_context: str, policy_context: str, chat_history: list[dict], user_query: str) -> str:
    """
    Construct the full prompt combining employee profile, policy chunks, and chat history.
    """
    history_text = ""
    for msg in chat_history[-6:]:  # last 3 turns
        role = "Employee" if msg["role"] == "user" else "HR Assistant"
        history_text += f"{role}: {msg['content']}\n"

    return f"""You are a knowledgeable and empathetic HR Policy Assistant for Tata Power Solar.
You help employees understand company policies and answer personalised HR queries.

Always cross-reference the employee's profile (designation, grade, leave balance, eligibility)
against the company policy excerpts to give accurate, personalised answers.
Be concise, friendly, and precise. If something is not covered in the policy, say so honestly.

=== EMPLOYEE PROFILE ===
{employee_context}

=== RELEVANT COMPANY POLICY EXCERPTS ===
{policy_context}

=== CONVERSATION HISTORY ===
{history_text}
=== CURRENT QUESTION ===
Employee: {user_query}

HR Assistant:"""


def chat(
    employee_context: str,
    collection: chromadb.Collection,
    llm: OllamaLLM,
    chat_history: list[dict],
    user_query: str,
) -> str:
    """Run one RAG-powered chat turn and return the assistant's reply."""
    policy_ctx = retrieve_policy_context(collection, user_query)
    prompt = build_prompt(employee_context, policy_ctx, chat_history, user_query)
    response = llm.invoke(prompt)
    return response.strip()


if __name__ == "__main__":
    # Quick smoke test
    col = build_vector_store()
    print("Collection doc count:", col.count())
    ctx = retrieve_policy_context(col, "how many annual leaves do employees get")
    print("\nSample retrieval:\n", ctx[:500])
