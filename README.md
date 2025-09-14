# RAG Invoice Extraction API

This repository demonstrates a **production-like RAG pipeline deployment**:

- **Local LLM** (`.gguf`) mounted as volume  
- **FAISS vector database** persisted outside Docker  
- **FastAPI** serving `/extract_invoice` endpoint  
- **Docker** for reproducibility  
- **GitHub Actions CI/CD** for automated build, push, and test  

---

## 🔹 Project Structure

rag-deployment/
├─ .github/workflows/rag-deploy.yml # CI/CD workflow
├─ app/main.py # FastAPI app
├─ requirements.txt # Python dependencies
├─ models/ # Mounted folder for .gguf model
│ └─ llama_model.gguf
├─ faiss_index/ # Mounted folder for FAISS DB
└─ README.md

---

## 🔹 How it Works

1. **Pre-trained model and FAISS DB**
   - `.gguf` LLaMA/Mistral model and FAISS index **mounted volumes**  
   - Allows large models without bloating Docker image  
   - FAISS DB persisted for **fast retrieval**  

2. **CI/CD Workflow**
   - Triggered on push to `main` (app, Dockerfile, or requirements changes)  
   - Steps:
     1. Checkout code  
     2. Build Docker image (`latest` + commit SHA)  
     3. Push to GitHub Container Registry (GHCR)  
     4. Run container **with mounted volumes**  
     5. Test `/extract_invoice` endpoint  

3. **FastAPI App**
   - `/extract_invoice` POST endpoint  
   - Input: `{"text": "<document_text>"}`  
   - Output: `{"method": "...", "invoice": "<invoice_number>"}`  

4. **Hybrid RAG**
   - Direct LLM extraction first  
   - If fails → use **vector search + keyword filter + cross-encoder re-ranking**  
   - LLM finally extracts invoice from best-ranked chunk  

5. **Docker**
   - Light image, model and FAISS mounted as volumes  
   - Can run locally, on GitHub Actions, or in cloud  

---

## 🔹 Local Setup & Test

1. Install dependencies:

```
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows
pip install -r requirements.txt
Run Docker with mounted volumes:


docker build -t rag-app .
docker run -p 8000:8000 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/faiss_index:/app/faiss_index \
  rag-app
Test endpoint:


curl -X POST "http://localhost:8000/extract_invoice" \
     -H "Content-Type: application/json" \
     -d '{"text":"INV-12345"}'
🔹 CI/CD (GitHub Actions)

Workflow: .github/workflows/rag-deploy.yml

Automates build, push, and test with mounted volumes

Versioned images: latest + commit SHA

Ensures endpoint works before pushing