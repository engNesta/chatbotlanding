#!/usr/bin/env python3
"""
Incremental FAISS updater for Aprobo RAG.

- Reads one or more JSONL files
- Supports both schemas:
    OLD: {"text": "...", "title": "...", "url": "...", "type": "..."}
    NEW: {"text": "...", "metadata": {"product_id": "...", "product_name": "...", "url": "...", "type": "...", ...}}
- Dedupes by MD5 of the FINAL CHUNK TEXT (most reliable)
- Loads existing FAISS and appends; if missing, initializes from the new chunks
- Saves an ingestion registry at <vectorstore_dir>.ingested_md5.json

Usage:
  python update_faiss.py \
    --jsonl /path/to/a.jsonl /path/to/b.jsonl \
    --vectorstore-dir data/vector_store/aprobo_en
"""

import os
import json
import argparse
import hashlib
from pathlib import Path
from typing import List, Dict, Any

from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS


# ------------------ helpers ------------------

def md5(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()

def clean_text(s: str) -> str:
    if not s:
        return ""
    # normalize whitespace but keep newlines that help semantics
    s = s.replace("\r", "")
    # collapse weird control chars
    s = "".join(ch if ch >= " " or ch in ("\n", "\t") else " " for ch in s)
    # trim trailing spaces per line
    s = "\n".join(line.strip() for line in s.split("\n"))
    # collapse 3+ blank lines → 2
    while "\n\n\n" in s:
        s = s.replace("\n\n\n", "\n\n")
    return s.strip()

def load_seen_hashes(registry_path: Path) -> set:
    if registry_path.exists():
        with open(registry_path, "r", encoding="utf-8") as f:
            return set(json.load(f))
    return set()

def save_seen_hashes(registry_path: Path, hashes: set) -> None:
    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(sorted(list(hashes)), f)

def coerce_metadata(item: Dict[str, Any]) -> Dict[str, Any]:
    """
    Prefer nested 'metadata'. Fall back to old flat keys.
    Ensure there's at least a 'title' for UI, and keep useful fields.
    """
    if isinstance(item.get("metadata"), dict):
        meta = dict(item["metadata"])
        # Ensure title present (use product_name or filename stem)
        if "title" not in meta or not meta.get("title"):
            meta["title"] = meta.get("product_name", "") or Path(meta.get("url", "")).stem
        return meta

    # old schema fallback
    return {
        "title": item.get("title", ""),
        "url": item.get("url", ""),
        "type": item.get("type", ""),
    }


# ------------------ main ------------------

def main():
    parser = argparse.ArgumentParser(description="Incrementally embed JSONL into FAISS (Aprobo).")
    parser.add_argument("--jsonl", nargs="+", required=True, help="One or more JSONL paths.")
    parser.add_argument("--vectorstore-dir", default="data/vector_store/aprobo_en", help="FAISS directory.")
    parser.add_argument("--chunk-size", type=int, default=500, help="Chunk size for embedding.")
    parser.add_argument("--chunk-overlap", type=int, default=100, help="Chunk overlap for embedding.")
    args = parser.parse_args()

    # env / embeddings
    load_dotenv()
    api_key = os.getenv("GEMINI_KEY")
    assert api_key, "GEMINI_KEY missing in .env"

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=api_key
    )

    vectorstore_dir = Path(args.vectorstore_dir)
    vectorstore_dir.mkdir(parents=True, exist_ok=True)

    # registry for chunk-level dedupe
    registry_path = Path(str(vectorstore_dir) + ".ingested_md5.json")
    seen_chunk_hashes = load_seen_hashes(registry_path)

    # 1) Gather NEW documents from JSONL files
    raw_docs: List[Document] = []
    total_lines = 0
    accepted_lines = 0

    for jsonl_path in args.jsonl:
        p = Path(jsonl_path).expanduser().resolve()
        if not p.exists():
            print(f"⚠️  JSONL not found: {p}")
            continue
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                total_lines += 1
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except Exception as e:
                    print(f"⚠️  Skipping bad JSON line in {p.name}: {e}")
                    continue

                text = clean_text(item.get("text", ""))
                if not text:
                    continue

                meta = coerce_metadata(item)
                raw_docs.append(Document(page_content=text, metadata=meta))
                accepted_lines += 1

    if not raw_docs:
        print("No valid lines found in the provided JSONL files.")
        return

    print(f"Read {total_lines} lines → accepted {accepted_lines} lines → splitting into chunks...")

    # 2) Split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    chunks = splitter.split_documents(raw_docs)

    if not chunks:
        print("No chunks produced from input. Nothing to do.")
        return

    # 3) Filter out chunks already embedded (by hash of chunk text)
    new_chunks: List[Document] = []
    new_hashes: List[str] = []

    for ch in chunks:
        text = clean_text(ch.page_content)
        if not text:
            continue
        h = md5(text)
        if h in seen_chunk_hashes:
            continue
        # keep cleaned text to be consistent with hash
        ch.page_content = text
        new_chunks.append(ch)
        new_hashes.append(h)

    print(f"Chunks produced: {len(chunks)} → NEW chunks to embed: {len(new_chunks)}")

    if not new_chunks:
        print("No new chunks to add. All caught up.")
        return

    # 4) Load or initialize FAISS
    idx_path = vectorstore_dir / "index.faiss"
    if idx_path.exists():
        vectorstore = FAISS.load_local(
            str(vectorstore_dir),
            embeddings=embeddings,
            allow_dangerous_deserialization=True
        )
        vectorstore.add_documents(new_chunks)
    else:
        # Must seed with at least one chunk
        vectorstore = FAISS.from_documents(new_chunks, embeddings)

    # 5) Save FAISS + registry
    vectorstore.save_local(str(vectorstore_dir))
    seen_chunk_hashes.update(new_hashes)
    save_seen_hashes(registry_path, seen_chunk_hashes)

    print(f"✅ Added {len(new_chunks)} new chunks into FAISS at: {vectorstore_dir}")
    print(f"   Registry: {registry_path}")

if __name__ == "__main__":
    main()
