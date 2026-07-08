[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/H1My89Vo)

# Research Assistant Agent for Paper Recommendations

A multilingual AI-powered research assistant that combines RAG pipelines, LangGraph agents, and scalable cloud infrastructure to help researchers discover and query academic papers.

---

## Project Overview

This project implements an AI-powered research assistant that enables researchers to:

- **Upload** academic papers for indexing into a RAG system
- **Query** the knowledge base in multiple languages (English, Spanish, French, Italian)
- **Receive** context-aware answers grounded in indexed papers
- **Discover** recommended research papers for further reading

### Key Features

- **AI Agent** - LangGraph-based orchestrator with reflection pattern for intelligent query processing
- **Multilingual Support** - Query and receive responses in 4 languages via MCP translation service
- **Domain-Aware RAG** - Papers categorized by AI, Security, and Other domains
- **Cloud-Native** - Milvus vector DB deployed on Google Kubernetes Engine via Terraform
- **Smart Retrieval** - Vector similarity search with HNSW indexing and cosine similarity
- **Language Reflection** - Detects query language mismatch and auto-corrects before translation

### Architecture Overview
![Flowchart.png](flowchart.png)

### Data Flow

1. **User** submits query via Streamlit in any supported language
2. **FastAPI** receives `POST /invoke` and passes state to LangGraph agent
3. **Reflect Language** node detects query language via Gemini 2.5 Flash, confirms/corrects selection
4. **Translate Query** converts query to English via MCP Translation Service (if needed)
5. **Retrieve** node queries Milvus for top-k similar chunks using cosine similarity
6. **Generate** node builds RAG prompt and gets grounded answer from Gemini 3 Flash Preview
7. **Translate Response** converts English answer back to user's language via MCP (if needed)
8. **Response** displayed with answer + top 2 recommended papers with arXiv links

---

## Components

### 1. Web Application (Streamlit)

**Location:** `streamlit/`

The web interface provides:

**Paper Upload**
- Upload multiple PDF academic papers
- Select research domain: AI | Security | Other

**Query Interface**
- Text input for research questions
- Language selection dropdown (English, Spanish, French, Italian)

**Response Display**
- Context-aware answer grounded in indexed papers
- Top 2 recommended research papers
- Response in user's selected language

**Running Locally:**

```bash
cd streamlit
pip install -r requirements.txt
streamlit run app.py
```

## Vector Database Schema (Milvus):
```
Collection: research_papers
├── id: auto-generated
├── text: string (chunk content)
├── vector: float_vector[1536]
├── metadata:
│   ├── paper_title: string
│   ├── domain: string (AI / Security / Other)
│   ├── filename: string
│   ├── source_id: int
│   └── chunk_id: int
```

---

## Setup & Installation


### Environment Variables

Create a `.env` file in the project root:

```bash
# LLM Configuration
GOOGLE_API_KEY=your_google_api_key

# Vector Database
MILVUS_URI=http://<milvus-external-ip>:19530

# MCP Translation Server
MCP_TOOL_URL=http://<mcp-server-ip>/mcp
```

### Local Development

1. **Clone the repository:**

```bash
git clone https://github.com/Spring-2026-GenAI-LLM-Apps/course-project-option-i-alanmohan.git
cd course-project-option-i-alanmohan
```

2. **Create virtual environment:**

```bash
python -m venv venv
source venv/bin/activate
```

3. **Collect papers and generate embeddings:**

```bash
pip install pypdf google-genai
python collect_research_papers.py
python create_pdf_embeddings.py
```

4. **Run Milvus indexing experiments (optional):**

```bash
pip install pymilvus python-dotenv
python milvus_paper_index_experiments.py
```

5. **Start MCP Translation Server:**

```bash
cd mcp-server
docker build -t mcp-translation-server .
docker run -d -p 9000:9000 mcp-translation-server
```

6. **Start the FastAPI backend:**

```bash
cd langgraph-rag/src
pip install -r ../requirements.txt
uvicorn api.server:app --host 0.0.0.0 --port 8000
```

7. **Start the Streamlit app:**

```bash
cd streamlit
pip install -r requirements.txt
streamlit run app.py
```

### GKE Deployment

## GK Deployment

Follow this exact process to deploy all services on GKE.

### Deployment Order (Important)

1. mcp server
2. langgraph
3. streamlit

### Step-by-Step Deployment Process

1. **Upload service folders to Google Cloud Shell**
    - Upload these folders to Cloud Shell:
      - `mcp-server/`
      - `langgraph-rag/`
      - `streamlit/`

2. **Build and push Docker images to GCP Artifact Registry**
    - Enter each directory one by one and build/push the Docker image to Artifact Registry.
    - Do this for all three services.

3. **Deploy from Artifact Registry to GKE**
    - Open each image in Artifact Registry.
    - Click **Deploy on GKE** for each service.
    - Deploy in the required order listed above.

4. **Configure environment variables during deployment**
    - While deploying **langgraph rag**, set:
      - `MCP_TOOL_URL` = URL of the deployed mcp server
    - While deploying **streamlit**, set:
      - `LANGGRAPH_API_BASE` = URL of the deployed langgraph service

5. **Configure autoscaling for each deployed service**
    - We have enabled auto-scaling with a minimum of 1 pod and a maximum of 5 pods.
    - The scaling trigger is set to CPU utilization >= 70%.


### Results

#### Indexing Time Results

| Index Type | Rows | Index Build Time (s) | Index Size |
|-----------|------|----------------------|------------|
| IVF_PQ | 1158 | 1.815 | 3.3M |
| DiskANN | 1158 | 5.644 | 13M |
| HNSW | 1158 | 1.295 | 20M |

From the experiments, HNSW had the fastest indexing time  while  IVF_PQ had the smallest index size. DiskANN had the longest indexing time. Based on this, HNSW is the best choice for our use case given the small dataset size the mempory usage is acceptable.

### Analysis


---

## Demo Videos

### Functional Demonstration

**Link:** [[Google Drive Link](https://drive.google.com/drive/folders/1xJWHvzZj0oh_DUaslKpBALA3YQBQ8I0O?usp=sharing)]

---

## Limitations & Assumptions

### Limitations

1. **Language Support:** Limited to English, Spanish, French, and Italian
2. **Paper Format:** Only PDF format is supported for upload
3. **Paper Language:** Papers are expected to be in English while indexing
4. **Index Scale:** Current setup optimized for ~30 papers

### Design Assumptions

1. Uploaded papers are valid academic PDFs with extractable text
2. Users accurately select the paper's domain during upload
3. arXiv API is available for resolving paper titles from filenames

### Known Trade-offs

| Decision | Trade-off | Rationale |
|----------|-----------|-----------|
| HNSW index | Higher memory usage | Best recall for small dataset |
| Gemini for all LLM tasks | API dependency / cost | Unified provider, strong multilingual support |
| Top-2 paper recommendations | May miss relevant papers | Keeps response concise and focused |

---

## References

---
- Used GenAI to help generate the architecture diagram in mermaid. 
- Used GenAI to help format and refine the README.
---
