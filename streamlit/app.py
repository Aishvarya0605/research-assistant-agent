# Majority of the code style is from class lecture and previous HW Assignment implementations

import os
import re
import requests
import streamlit as st
from io import BytesIO
from pypdf import PdfReader

API_BASE = os.getenv(
    "LANGGRAPH_API_BASE",
    "http://localhost:8000"
).rstrip("/")


# Language options
LANGUAGE_OPTIONS = {
    "English": "en",
    "Spanish": "es",
    "French": "fr",
    "Italian": "it",
}

# Helper function to resolve the paper url
def resolve_paper_url(paper: dict) -> str:
    url = (paper.get("pdf_url") or paper.get("url") or "").strip()
    if url:
        return url

    filename = (paper.get("filename") or "").strip()
    match = re.match(r"^(\d{4}\.\d{4,5}v\d+)\.pdf$", filename)
    if match:
        return f"https://arxiv.org/abs/{match.group(1)}"
    return ""

# Helper function to extract the text from the uploaded pdf file
def extract_text_from_pdf(uploaded_file) -> str:
    pdf_bytes = uploaded_file.read()
    pdf_reader = PdfReader(BytesIO(pdf_bytes))
    text = "\n".join((page.extract_text() or "") for page in pdf_reader.pages)
    return text


st.title("AI Research Assistant")

st.header("Upload Files")
uploaded = st.file_uploader(
    "Upload research papers(PDF)",
    type=["pdf"],
    accept_multiple_files=True
)

# Select the research domain
domain = st.selectbox("Research Domain", ["AI", "Security", "Other"])

# Read the file contents and index them
if st.button("Upload and Index", type="primary") and uploaded:
    contents = []
    for f in uploaded:
        try:
            text = extract_text_from_pdf(f)
            if text.strip():
                contents.append({
                    "file_content": text,
                    "file_name": f.name,
                    "domain": domain,
                })
        except Exception as e:
            st.error(f"Could not read {f.name}: {e}")

    if contents:
        try:
            payload = {"action": "upload", "contents": contents, "index_type": "HNSW"}
            r = requests.post(f"{API_BASE}/invoke", json=payload, timeout=120)
            r.raise_for_status()
            st.success("Paper uploaded and indexed successfully")
        except requests.exceptions.RequestException as e:
            st.error("Request failed: " + str(e))

# Query the index
st.header(" Input Query")

language = st.selectbox("Query Language", list(LANGUAGE_OPTIONS.keys()))
query = st.text_input("Enter your query")

if st.button("Search") and query.strip():
    # Payload for querying
    payload = {
                "action": "query",
                "user_query": query.strip(),
                "language_selected": LANGUAGE_OPTIONS[language],
                "top_k": 10,
                "index_type": "HNSW",
            }
    try:
        r = requests.post(f"{API_BASE}/invoke", json=payload, timeout=60)
        r.raise_for_status()
        body = r.json()
        result = body.get("result", {})
        st.subheader("Answer")
        st.write(result.get("final_output", "No answer returned."))

        # Relevant papers
        papers = result.get("relevant_papers", [])
        if papers:
            st.subheader("Relevant Papers")
            for i, paper in enumerate(papers, 1):
                paper_title = (
                    paper.get("title")
                    or paper.get("paper_title")
                    or paper.get("filename")
                    or "Unknown"
                )
                paper_url = resolve_paper_url(paper)
                domain_text = paper.get("domain", "")

                if paper_url:
                    st.markdown(f"{i}. **{paper_title}** — {domain_text} ([{paper_url}]({paper_url}))")
                else:
                    st.write(f"{i}. **{paper_title}** — {domain_text}")
    except requests.exceptions.RequestException as e:   
        st.error("Request failed: " + str(e))