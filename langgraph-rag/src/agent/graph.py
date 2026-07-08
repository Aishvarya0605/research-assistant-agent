# LangGraph RAG Agent
# Majority of the is from class notes and previous HW Assignment implementations
# Used Generative AI in few places to help in debugging

import os
import re
from typing import TypedDict, List, Dict, Any, Optional, Annotated
import arxiv

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph.message import add_messages
from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import SystemMessage, HumanMessage

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_milvus import Milvus
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_text_splitters import RecursiveCharacterTextSplitter


COLLECTION = os.getenv("MILVUS_COLLECTION", "research_papers")
MILVUS_URI = os.getenv("MILVUS_URI", "http://35.238.95.130:19530")
MILVUS_TOKEN = os.getenv("MILVUS_TOKEN", "")
DEFAULT_INDEX_TYPE = os.getenv("INDEX_TYPE", "HNSW").upper()
DEFAULT_TOP_K = int(os.getenv("TOP_K", "4"))
LLM_MODEL = os.getenv("GEMINI_LLM_MODEL", "gemini-3-flash-preview")
EMB_MODEL = os.getenv("GEMINI_EMB_MODEL", "gemini-embedding-001")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "2000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
TRANSLATOR_URL = os.getenv("TRANSLATOR_URL", "http://localhost:1111")
MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "")
MCP_TOOL_URL = os.getenv("MCP_TOOL_URL", MCP_SERVER_URL or "http://35.239.90.193/mcp")
SUPPORTED_LANGUAGES = {"en", "es", "fr", "it"}

os.environ["GOOGLE_API_KEY"] = "******"

class PaperState(TypedDict):
    title: str
    filename: str
    domain: str


class AgentState(TypedDict, total=False):
    action: str
    contents: List[dict]

    user_query: str
    language_selected: str
    language_reflection: str
    language_match: bool
    translated_english_query: str

    chunks_retrieved: List[str]
    chunks_metadata: List[dict]

    answer_english: str
    relevant_papers: List[PaperState]
    final_output: str

    index_type: str
    top_k: int


class MCPToolState(TypedDict):
    messages: Annotated[list, add_messages]


_llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0)
_llm_reflect = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
_embeddings = GoogleGenerativeAIEmbeddings(model=EMB_MODEL)

# MCP tool prompt for the translator tool
MCP_PROMPT = """#Role: You are a research assistant tool orchestrator.
#Task: Use available translator MCP tool to translate text between supported languages.
#Requirements:
- Supported languages are: en, es, fr, it.
- Return only the translated text.
- Preserve technical terms, names, and citations.
- If translation is not possible, return the original text unchanged.
"""

_MCP_GRAPH: Optional[Any] = None


# https://pypi.org/project/arxiv/1.4.8/
# Using these helper functions to extract the arxiv id from the filename and fetch the title from the arxiv id
def _extract_arxiv_id_from_filename(filename: str) -> str:
    name = (filename or "").strip()
    match = re.match(r"^(\d{4}\.\d{4,5}v\d+)\.pdf$", name)
    return match.group(1) if match else ""


def _fetch_arxiv_title(arxiv_id: str) -> str:
    if not arxiv_id:
        return ""

    try:
        search = arxiv.Search(id_list=[arxiv_id], max_results=1)
        result = next(search.results(), None)
        if result is None:
            return ""
        title = re.sub(r"\s+", " ", (result.title or "").strip())
        return title
    except Exception:
        return ""


# Helper function to convert the content to text
def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        ]
        return "\n".join(t.strip() for t in parts if t.strip())
    if isinstance(content, dict) and isinstance(content.get("text"), str):
        return content["text"]
    return str(content) if content is not None else ""


async def make_mcp_graph() -> Any:
    if not MCP_TOOL_URL:
        raise ValueError("MCP tool URL is not configured")

    client = MultiServerMCPClient(
        {
            "research_tools": {
                "transport": "http",
                "url": MCP_TOOL_URL,
            }
        }
    )

    tools = await client.get_tools()
    llm_with_tools = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0).bind_tools(tools)
    tool_node = ToolNode(tools)

    def llm_node(state: MCPToolState) -> Dict[str, Any]:
        messages = state["messages"]
        if not messages or getattr(messages[0], "type", "") != "system":
            messages = [SystemMessage(content=MCP_PROMPT)] + messages
        resp = llm_with_tools.invoke(messages)
        return {"messages": [resp]}

    g = StateGraph(MCPToolState)
    g.add_node("llm", llm_node)
    g.add_node("tools", tool_node)
    g.set_entry_point("llm")
    g.add_conditional_edges("llm", tools_condition, {"tools": "tools", END: END})
    g.add_edge("tools", "llm")

    return g.compile()


async def get_mcp_graph() -> Any:
    global _MCP_GRAPH
    if _MCP_GRAPH is None:
        _MCP_GRAPH = await make_mcp_graph()
    return _MCP_GRAPH


async def call_mcp_tool(prompt: str) -> str:
    graph = await get_mcp_graph()
    out = await graph.ainvoke({"messages": [HumanMessage(content=prompt)]})
    messages = out.get("messages", [])
    if not messages:
        return ""
    last_content = getattr(messages[-1], "content", "")
    return _content_to_text(last_content)


# Helper function to translate the text with the MCP tool
async def translate_with_mcp(text: str, source: str, target: str) -> str:
    if not text or source == target:
        return text

    if source not in SUPPORTED_LANGUAGES or target not in SUPPORTED_LANGUAGES:
        return text

    prompt = (
        "Translate the following text exactly.\n"
        f"Source language: {source}\n"
        f"Target language: {target}\n"
        "Return only translated text.\n\n"
        f"Text:\n{text}"
    )

    translated = (await call_mcp_tool(prompt)).strip()
    return translated if translated else text


def init_milvus_conn(index_type: str) -> Milvus:
    conn_args = {"uri": MILVUS_URI}
    if MILVUS_TOKEN:
        conn_args["token"] = MILVUS_TOKEN

    index_params = {
        "index_type": DEFAULT_INDEX_TYPE,
        "metric_type": "COSINE",
        "params": {"M": 16, "efConstruction": 200},
    }
    search_params = {"metric_type": "COSINE", "params": {"ef": 64}}

    return Milvus(
        embedding_function=_embeddings,
        collection_name=COLLECTION,
        connection_args=conn_args,
        index_params=index_params,
        search_params=search_params,
        auto_id=True,
        drop_old=False,
    )


def chunk_texts(raw_texts: List[str], paper_metadata: dict) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    docs: List[Document] = []
    for i, text in enumerate(raw_texts):
        base = Document(page_content=text, metadata={"source_id": i, **paper_metadata})
        chunks = splitter.split_documents([base])
        for j, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = j
        docs.extend(chunks)
    return docs


def route(state: AgentState) -> str:
    return "upload" if state.get("action") == "upload" else "reflect_language"


def entry_node(state: AgentState, config: RunnableConfig) -> AgentState:
    return state

# Helper function to reflect the language of the user's query 
# and confirm if the language selected by the user and the lanuage of the query are the same
def reflect_language_node(state: AgentState, config: RunnableConfig) -> AgentState:
    selected = (state.get("language_selected") or "en").lower()
    if selected not in SUPPORTED_LANGUAGES:
        selected = "en"

    query = state.get("user_query", "")
    prompt = f"""You are a strict language detector.
Given selected language code and user query text, detect the query language.
Supported language codes only: en, es, fr, it.

Return EXACTLY this format:
Selected: <code>
Detected: <code>
Match: <YES or NO>

Selected: {selected}
Query: {query}
"""

    response = _llm_reflect.invoke(prompt)
    refl_text = _content_to_text(getattr(response, "content", response)).strip()

    detected = selected
    match = True
    for line in refl_text.splitlines():
        low = line.lower().strip()
        if low.startswith("detected:"):
            detected_language = line.split(":", 1)[1].strip().lower()
            if detected_language in SUPPORTED_LANGUAGES:
                detected = detected_language
        elif low.startswith("match:"):
            match_value = line.split(":", 1)[1].strip().upper()
            match = match_value == "YES"

    state["language_reflection"] = refl_text
    state["language_match"] = match
    state["language_selected"] = detected if not match else selected
    return state


def upload_node(state: AgentState, config: RunnableConfig) -> AgentState:
    contents = state.get("contents", [])
    if not contents:
        return state

    vector_store = init_milvus_conn(state.get("index_type", DEFAULT_INDEX_TYPE))
    for content in contents:
        file_content = (content.get("file_content") or "").strip()
        file_name = (content.get("file_name") or "").strip() or "Unknown"
        domain = (content.get("domain") or "Other").strip()

        if not file_content:
            continue

        metadata = {
            "paper_title": file_name,
            "domain": domain,
            "filename": file_name,
        }
        docs = chunk_texts([file_content], metadata)
        if docs:
            vector_store.add_documents(docs)
    return state


# Helper function to translate the user's query to English if the language selected by the user is not English
async def translate_query_node(state: AgentState, config: RunnableConfig) -> AgentState:
    language = (state.get("language_selected") or "en").lower()
    if language not in SUPPORTED_LANGUAGES:
        language = "en"
    state["language_selected"] = language

    query = state.get("user_query", "")
    if language == "en":
        state["translated_english_query"] = query
    else:
        state["translated_english_query"] = await translate_with_mcp(query, language, "en")
    return state


def retrieve_node(state: AgentState, config: RunnableConfig) -> AgentState:
    question = state.get("translated_english_query", "")
    top_k = int(state.get("top_k", DEFAULT_TOP_K))

    vs = init_milvus_conn(state.get("index_type", DEFAULT_INDEX_TYPE))
    docs_with_scores = vs.similarity_search_with_score(question, k=top_k)

    docs = [doc for doc, _ in docs_with_scores]
    state["chunks_retrieved"] = [doc.page_content for doc in docs]
    state["chunks_metadata"] = [
        {**doc.metadata, "cosine_similarity": float(score)}
        for doc, score in docs_with_scores
    ]

    # Sort the papers by the score in descending order
    best_by_title: Dict[str, Dict[str, Any]] = {}
    for doc, score in docs_with_scores:
        metadata = doc.metadata or {}
        title = metadata.get("paper_title") or metadata.get("filename") or "Unknown"
        current = best_by_title.get(title)
        if current is None or float(score) > float(current["score"]):
            best_by_title[title] = {
                "score": float(score),
                "paper": {
                    "title": title,
                    "filename": metadata.get("filename", ""),
                    "domain": metadata.get("domain", "Other"),
                },
            }
    
    ranked = sorted(best_by_title.values(), key=lambda x: x["score"], reverse=True)
    top_papers = [item["paper"] for item in ranked[:2]]

    for paper in top_papers:
        current_title = (paper.get("title") or "").strip()
        filename = (paper.get("filename") or "").strip()
        if current_title and current_title.lower() != "unknown" and current_title != filename:
            continue
        arxiv_id = _extract_arxiv_id_from_filename(filename)
        resolved_title = _fetch_arxiv_title(arxiv_id)
        if resolved_title:
            paper["title"] = resolved_title

    state["relevant_papers"] = top_papers
    return state


def generate_node(state: AgentState, config: RunnableConfig) -> AgentState:
    question = state.get("translated_english_query", "")
    chunks = state.get("chunks_retrieved", [])
    metadata = state.get("chunks_metadata", [])

    if chunks:
        context_block = "\n\n".join(
            f"[Source: {m.get('paper_title', 'Unknown')}]\n{c}"
            for c, m in zip(chunks, metadata)
        )
    else:
        context_block = "(No relevant documents found.)"

    prompt = f"""#Role: You are an academic research assistant.

#Task: Answer the user's question using ONLY the provided context from academic papers.

#Context:
{context_block}

#Question: {question}

#Format: A clear, well-structured answer with citations to the source papers.

#Requirements / Constraints:
- Use ONLY information from the provided context.
- Cite which paper(s) the information comes from.
- If the context does not contain enough information, say "I don't have enough information from the indexed papers to answer this question."
- Do NOT make up or hallucinate information.

#Answer:"""

    resp = _llm.invoke(prompt)
    state["answer_english"] = _content_to_text(resp.content)
    return state


# Helper function to translate the answer to the user's language if the language selected by the user is not English
async def translate_response_node(state: AgentState, config: RunnableConfig) -> AgentState:
    lang = state.get("language_selected", "en")
    answer = state.get("answer_english", "")

    if lang == "en":
        state["final_output"] = answer
    else:
        state["final_output"] = await translate_with_mcp(answer, "en", lang)
    return state


def build_graph():
    graph_builder = StateGraph(AgentState)
    graph_builder.add_node("entry", entry_node)
    graph_builder.add_node("upload", upload_node)
    graph_builder.add_node("reflect_language", reflect_language_node)
    graph_builder.add_node("translate_query", translate_query_node)
    graph_builder.add_node("retrieve", retrieve_node)
    graph_builder.add_node("generate", generate_node)
    graph_builder.add_node("translate_response", translate_response_node)

    graph_builder.set_entry_point("entry")
    graph_builder.add_conditional_edges(
        "entry",
        route,
        {
            "upload": "upload",
            "reflect_language": "reflect_language",
        },
    )
    graph_builder.add_edge("upload", END)
    graph_builder.add_edge("reflect_language", "translate_query")
    graph_builder.add_edge("translate_query", "retrieve")
    graph_builder.add_edge("retrieve", "generate")
    graph_builder.add_edge("generate", "translate_response")
    graph_builder.add_edge("translate_response", END)
    return graph_builder.compile()


graph = build_graph()
