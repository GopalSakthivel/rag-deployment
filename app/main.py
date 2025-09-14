from fastapi import FastAPI
from pydantic import BaseModel
import re
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import LlamaCpp
from sentence_transformers import CrossEncoder
from langchain.docstore.document import Document

app = FastAPI()

class RequestBody(BaseModel):
    text: str

# -------------------------------
# Load models once at startup
# -------------------------------
llm = LlamaCpp(
    model_path="/app/models/llama_model.gguf",  # mounted volume path
    n_ctx=2048,
    n_threads=4,
    temperature=0
)

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# FAISS DB will be loaded at startup if persisted, otherwise built on first request
vector_db = None

def build_vector_db(doc_text):
    global vector_db
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    chunks = splitter.create_documents([doc_text])
    vector_db = FAISS.from_documents(chunks, embedding_model)
    # Persist to mounted folder for production
    vector_db.save_local("/app/faiss_index")

def hybrid_retrieval(query, keyword="invoice", k=5):
    docs = vector_db.similarity_search(query, k=k)
    filtered = [doc for doc in docs if keyword.lower() in doc.page_content.lower()]
    return filtered if filtered else docs

@app.post("/extract_invoice")
def extract_invoice(data: RequestBody):
    doc_text = data.text

    # Step 1: Direct LLM extraction
    direct_answer = llm(f"Extract the Invoice Number from the following text. Text:\n{doc_text}").strip()
    invoice_regex = re.findall(r"(?:INV|Invoice)\s*[:\-]?\s*(\d+)", direct_answer)
    if invoice_regex:
        return {"method": "direct", "invoice": invoice_regex[0]}

    # Step 2: Hybrid RAG
    global vector_db
    if vector_db is None:
        try:
            vector_db = FAISS.load_local("/app/faiss_index", embedding_model)
        except:
            build_vector_db(doc_text)

    candidate_docs = hybrid_retrieval("What is the invoice number?", keyword="invoice", k=5)
    pairs = [("What is the invoice number?", doc.page_content) for doc in candidate_docs]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(candidate_docs, scores), key=lambda x: x[1], reverse=True)
    best_doc = ranked[0][0]

    # Step 3: LLM on best context
    answer = llm(f"From the following text, extract ONLY the Invoice Number:\n{best_doc.page_content}").strip()
    rag_match = re.findall(r"(?:INV|Invoice)\s*[:\-]?\s*(\d+)", answer)
    if rag_match:
        return {"method": "RAG+ReRank", "invoice": rag_match[0]}
    return {"method": "RAG+ReRank", "invoice": None, "warning": "Could not extract invoice number"}
