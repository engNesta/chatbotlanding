# 📁 app/chains/qa_chains.py

import os
from pathlib import Path
from typing import Dict, Any

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import ChatOpenAI  # OpenAI chat wrapper (LangChain) 📌
from langchain_core.prompts import PromptTemplate
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain

# top of file
from langchain_core.callbacks import BaseCallbackHandler
from datetime import datetime

class OpenAILogger(BaseCallbackHandler):
    def on_llm_start(self, serialized, prompts, **kwargs):
        # This fires right before OpenAI is called
        model = getattr(_llm, "model_name", "unknown")
        print(f"[{datetime.now().isoformat()}] LLM start :: provider=openai model={model} prompts={len(prompts)}")

    def on_llm_end(self, response, **kwargs):
        # Token usage is exposed by OpenAI/LC when available
        model = getattr(_llm, "model_name", "unknown")
        usage = None
        try:
            # Newer LC: response.llm_output may contain token usage
            usage = response.llm_output.get("token_usage")
        except Exception:
            pass
        print(f"[{datetime.now().isoformat()}] LLM end   :: provider=openai model={model} usage={usage}")

# -------------------- env --------------------
load_dotenv()

GEMINI_KEY = os.getenv("GEMINI_KEY")
assert GEMINI_KEY, "GEMINI_KEY missing in .env"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
assert OPENAI_API_KEY, "OPENAI_API_KEY missing in .env"

# Model & reasoning knobs (override in .env if you like)
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")  # fast + strong for RAG
# For reasoning models like o3-mini you can set: low|medium|high (optional)
OPENAI_REASONING_EFFORT = os.getenv("OPENAI_REASONING_EFFORT", "").strip().lower()

# Retrieval depth
RETRIEVER_K = int(os.getenv("RETRIEVER_K", "6"))

# -------------------- embeddings + LLM --------------------
_embedding = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=GEMINI_KEY,
)

# Build model_kwargs only when using a reasoning model (e.g., "o3-mini")
_model_kwargs: Dict[str, Any] = {}
if OPENAI_MODEL.startswith("o3") and OPENAI_REASONING_EFFORT in {"low", "medium", "high"}:
    # Reasoning models support a configurable effort knob; LangChain forwards kwargs to the SDK
    # (see OpenAI reasoning docs). :contentReference[oaicite:1]{index=1}
    _model_kwargs["reasoning"] = {"effort": OPENAI_REASONING_EFFORT}

_llm = ChatOpenAI(
    model=OPENAI_MODEL,
    api_key=OPENAI_API_KEY,
    temperature=0.3,
    callbacks=[OpenAILogger()],
    **_model_kwargs,
)

# -------------------- vectorstores --------------------
VECTORSTORE_DIRS: Dict[str, str] = {
    "aprobo": "data/vector_store/aprobo_en",
    # add more when ready:
    # "stim": "data/vector_store/stim_en",
    # "youngstival": "data/vector_store/youngstival_en",
}

def _prompt_for(company_display: str) -> PromptTemplate:
    # ConversationalRetrievalChain expects {context} and {question}
    return PromptTemplate.from_template(
        f"""You are {company_display}'s intelligent assistant.
Use ONLY the context to answer precisely. If the answer is not in the context, say you don't know.

Context:
{{context}}

Customer Question:
{{question}}

Answer in clear, concise English:"""
    )

# Cache of active sessions
_company_sessions: Dict[str, Dict[str, Any]] = {}

def _load_chain(company: str) -> Dict[str, Any]:
    if company not in VECTORSTORE_DIRS:
        raise ValueError(f"Unknown company '{company}'. Available: {list(VECTORSTORE_DIRS)}")

    vs_dir = VECTORSTORE_DIRS[company]
    if not Path(vs_dir, "index.faiss").exists():
        raise FileNotFoundError(
            f"FAISS index not found at {vs_dir}/index.faiss. Build/update it first."
        )

    vs = FAISS.load_local(
        vs_dir,
        embeddings=_embedding,
        allow_dangerous_deserialization=True,
    )

    retriever = vs.as_retriever(search_kwargs={"k": RETRIEVER_K})
    prompt = _prompt_for(company.capitalize())
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

    chain = ConversationalRetrievalChain.from_llm(
        llm=_llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=False,
        combine_docs_chain_kwargs={"prompt": prompt},
    )

    return {"chain": chain, "memory": memory, "q": 0, "vs": vs}

def _get_session(company: str) -> Dict[str, Any]:
    if company not in _company_sessions:
        _company_sessions[company] = _load_chain(company)
    return _company_sessions[company]

# -------------------- public API --------------------
def answer_company_question(company: str, question: str) -> str:
    session = _get_session(company)
    session["q"] += 1

    # simple free-tier limiter
    if session["q"] > 5:
        return "You've reached the free limit. Want more? Contact us."

    result = session["chain"].invoke({"question": question})
    return result.get("answer") or result.get("result") or "No answer."

def vectorstore_status(company: str) -> dict:
    vs_dir = VECTORSTORE_DIRS.get(company)
    if not vs_dir:
        return {"company": company, "status": "unknown_company"}

    faiss_ok = Path(vs_dir, "index.faiss").exists()
    pkl_ok = Path(vs_dir, "index.pkl").exists()
    size = None
    try:
        vs = _get_session(company)["vs"]
        size = getattr(vs, "index", None).ntotal if hasattr(vs, "index") else None
    except Exception:
        pass

    return {
        "company": company,
        "vectorstore_dir": vs_dir,
        "faiss_present": faiss_ok,
        "pkl_present": pkl_ok,
        "loaded_vector_count": size,
        "retriever_k": RETRIEVER_K,
        "openai_model": OPENAI_MODEL,
        "reasoning_effort": OPENAI_REASONING_EFFORT or None,
    }

def refresh_company_session(company: str) -> dict:
    """Drop and recreate the chain (e.g., after updating FAISS on disk)."""
    if company in _company_sessions:
        _company_sessions.pop(company, None)
    _company_sessions[company] = _load_chain(company)
    return {"company": company, "status": "reloaded"}

def llm_identity() -> dict:
    return {
        "provider": "openai",
        "model": getattr(_llm, "model_name", "unknown"),
        "using_openai_llm": _llm.__class__.__name__ == "ChatOpenAI"
    }
