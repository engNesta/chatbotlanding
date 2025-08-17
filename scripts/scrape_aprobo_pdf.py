#!/usr/bin/env python3
"""
Local PDF → English JSONL (append) with canonical schema + optional FAISS update.

Schema per JSONL line:
{
  "id": "md5(url|type|page|chunk|table|first200chars(text))",
  "text": "ENGLISH TEXT",
  "title": "Human Title",
  "url": "/abs/path/to/file.pdf",
  "type": "summary|page_chunk|table",
  "page": 3,            # optional (page_chunk)
  "chunk": 2,           # optional (page_chunk)
  "table_index": 1,     # optional (table)
  "batch_id": "YYYYMMDD_HHMMSS"
}

Usage:
  python scrape_aprobo_pdf.py /path/to/pdfs \
    --jsonl /path/to/data/aprobo_docs/aprobo_embeddings_ready_20250719_132149.jsonl

  # also update FAISS right after appending:
  python scrape_aprobo_pdf.py /path/to/pdfs \
    --jsonl /path/to/data/.../aprobo_embeddings_ready_20250719_132149.jsonl \
    --update-faiss --vectorstore-dir data/vector_store/aprobo_en
"""

import os
import re
import glob
import json
import time
import argparse
import hashlib
from pathlib import Path
from datetime import datetime
from typing import List, Tuple

import pdfplumber
from dotenv import load_dotenv

# LangChain (same stack you already use)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS


# -------------------- helpers --------------------

def clean_text(s: str) -> str:
    if not s:
        return ""
    s = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    text = clean_text(text)
    if not text:
        return []
    out, n, i = [], len(text), 0
    while i < n:
        j = min(i + chunk_size, n)
        out.append(text[i:j])
        if j >= n:
            break
        i = max(0, j - overlap)
    return out

def make_id(url: str, type_: str, text: str, page=None, chunk=None, table_index=None) -> str:
    base = f"{url}|{type_}|{page}|{chunk}|{table_index}|{text[:200]}"
    return hashlib.md5(base.encode("utf-8")).hexdigest()

def collect_pdf_paths(inputs: List[str]) -> List[str]:
    files: List[str] = []
    for inp in inputs:
        p = Path(inp)
        if p.is_dir():
            files += [str(x) for x in p.rglob("*.pdf")]
            files += [str(x) for x in p.rglob("*.PDF")]
        elif p.is_file() and p.suffix.lower() == ".pdf":
            files.append(str(p))
        else:
            files += glob.glob(inp)
    return sorted({f for f in files if f.lower().endswith(".pdf")})


# -------------------- PDF extraction --------------------

def extract_pdf(path: str) -> Tuple[List[str], List[str]]:
    """Return (page_texts, tables_as_csv_strings)."""
    page_texts, tables = [], []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            # text
            try:
                txt = page.extract_text() or ""
            except Exception:
                txt = ""
            page_texts.append(clean_text(txt))
            # tables
            try:
                for t in page.extract_tables() or []:
                    rows = []
                    for row in t:
                        cells = [clean_text(c) if c else "" for c in row]
                        rows.append(",".join('"' + c.replace('"', '""') + '"' for c in cells))
                    csv_str = "\n".join(rows).strip()
                    if csv_str:
                        tables.append(csv_str)
            except Exception:
                pass
    return page_texts, tables


# -------------------- translation (SV → EN) --------------------

class Translator:
    def __init__(self, api_key: str, model: str = "gemini-1.5-flash", temperature: float = 0.0, rate_delay: float = 0.5):
        self.client = ChatGoogleGenerativeAI(model=model, temperature=temperature, google_api_key=api_key)
        self.rate_delay = rate_delay

    def sv_to_en(self, text: str) -> str:
        if not text:
            return ""
        prompt = (
            "Translate the following Swedish text into clear, neutral English. "
            "Return only the translation, with no extra commentary:\n\n" + text
        )
        try:
            out = self.client.invoke(prompt).content or ""
            # gentle pacing to avoid rate issues
            time.sleep(self.rate_delay)
            return clean_text(out)
        except Exception as e:
            print(f"⚠️  Translation error ({e}); keeping original text.")
            return text


# -------------------- JSONL append + registry --------------------

def append_records(jsonl_path: str, records: List[dict]):
    os.makedirs(os.path.dirname(jsonl_path) or ".", exist_ok=True)
    with open(jsonl_path, "a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

def load_registry(path: str) -> set:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return set(json.load(f))
    return set()

def save_registry(path: str, hashes: set):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sorted(list(hashes)), f)


# -------------------- FAISS updater (optional) --------------------

def update_faiss(jsonl_path: str, vectorstore_dir: str, api_key: str, extra_split: bool = True) -> int:
    # registry for what’s already embedded into this FAISS dir
    hash_reg = f"{vectorstore_dir}.ingested_md5.json"
    seen = load_registry(hash_reg)

    incoming_docs = []
    new_hashes = []

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            txt = clean_text(obj.get("text", ""))
            if not txt:
                continue
            h = hashlib.md5(txt.encode("utf-8")).hexdigest()
            if h in seen:
                continue
            incoming_docs.append(Document(
                page_content=txt,
                metadata={
                    "title": obj.get("title", ""),
                    "url": obj.get("url", ""),
                    "type": obj.get("type", ""),
                    "page": obj.get("page"),
                    "chunk": obj.get("chunk"),
                    "table_index": obj.get("table_index"),
                    "batch_id": obj.get("batch_id", "")
                }
            ))
            new_hashes.append(h)

    if not incoming_docs:
        print("FAISS update: no new records.")
        return 0

    if extra_split:
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
        docs = splitter.split_documents(incoming_docs)
    else:
        docs = incoming_docs

    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=api_key)

    idx_path = Path(vectorstore_dir, "index.faiss")
    if idx_path.exists():
        vs = FAISS.load_local(vectorstore_dir, embeddings=embeddings, allow_dangerous_deserialization=True)
    else:
        os.makedirs(vectorstore_dir, exist_ok=True)
        vs = FAISS.from_documents([], embeddings)

    vs.add_documents(docs)
    vs.save_local(vectorstore_dir)

    seen.update(new_hashes)
    save_registry(hash_reg, seen)

    print(f"✅ Added {len(docs)} new chunks into FAISS at: {vectorstore_dir}")
    return len(docs)


# -------------------- main pipeline --------------------

def main():
    load_dotenv()
    gemini_key = os.getenv("GEMINI_KEY")
    assert gemini_key, "GEMINI_KEY missing in .env"

    ap = argparse.ArgumentParser(description="Extract local PDFs, translate SV→EN, append to JSONL (canonical schema), optional FAISS update.")
    ap.add_argument("inputs", nargs="+", help="PDF file(s), folder(s), or globs (e.g., /path/pdfs or 'docs/*.pdf')")
    ap.add_argument("--jsonl", required=True, help="Existing JSONL to append to (created if missing)")
    ap.add_argument("--registry", default=None, help="MD5 registry for JSONL appends (default: <jsonl>.ingested_md5.json)")
    ap.add_argument("--chunk-size", type=int, default=1200)
    ap.add_argument("--overlap", type=int, default=150)
    ap.add_argument("--no-summary", action="store_true", help="Skip adding summary records")
    ap.add_argument("--model", default="gemini-1.5-flash", help="Gemini model for translation")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--rate-delay", type=float, default=0.5)
    ap.add_argument("--update-faiss", action="store_true", help="Update FAISS after appending")
    ap.add_argument("--vectorstore-dir", default="data/vector_store/aprobo_en")
    args = ap.parse_args()

    # Collect PDFs
    pdf_paths = collect_pdf_paths(args.inputs)
    if not pdf_paths:
        print("No PDFs found for the given inputs.")
        return

    # JSONL append registry (dedupe based on final EN text hash)
    jsonl_registry = args.registry or f"{args.jsonl}.ingested_md5.json"
    seen_text_hashes = load_registry(jsonl_registry)

    translator = Translator(api_key=gemini_key, model=args.model, temperature=args.temp, rate_delay=args.rate_delay)
    batch_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    to_write: List[dict] = []

    for i, pdf in enumerate(pdf_paths, 1):
        abs_path = os.path.abspath(pdf)
        title = Path(abs_path).stem
        print(f"[{i}/{len(pdf_paths)}] {abs_path}")

        page_texts, tables = extract_pdf(abs_path)
        if not any(page_texts) and not any(tables):
            print("  ⚠️  No extractable content. Skipping.")
            continue

        # Summary (first 2 pages)
        if not args.no_summary:
            summary_src = clean_text(" ".join(page_texts[:2]))[:800]
            if summary_src:
                summary_en = translator.sv_to_en(summary_src)
                h = hashlib.md5(summary_en.encode("utf-8")).hexdigest()
                if h not in seen_text_hashes:
                    to_write.append({
                        "id": make_id(abs_path, "summary", summary_en),
                        "text": f"{title}. {summary_en}",
                        "title": title,
                        "url": abs_path,
                        "type": "summary",
                        "batch_id": batch_id
                    })
                    seen_text_hashes.add(h)

        # Page chunks
        for p_idx, ptxt in enumerate(page_texts, start=1):
            if not ptxt:
                continue
            for c_idx, ch in enumerate(chunk_text(ptxt, args.chunk_size, args.overlap), start=1):
                en = translator.sv_to_en(ch)
                if not en:
                    continue
                h = hashlib.md5(en.encode("utf-8")).hexdigest()
                if h in seen_text_hashes:
                    continue
                to_write.append({
                    "id": make_id(abs_path, "page_chunk", en, page=p_idx, chunk=c_idx),
                    "text": en,
                    "title": title,
                    "url": abs_path,
                    "type": "page_chunk",
                    "page": p_idx,
                    "chunk": c_idx,
                    "batch_id": batch_id
                })
                seen_text_hashes.add(h)

        # Tables
        for t_idx, t in enumerate(tables, start=1):
            t_small = t if len(t) <= 8000 else t[:8000]
            en_table = translator.sv_to_en(t_small)
            if not en_table:
                continue
            h = hashlib.md5(en_table.encode("utf-8")).hexdigest()
            if h in seen_text_hashes:
                continue
            to_write.append({
                "id": make_id(abs_path, "table", en_table, table_index=t_idx),
                "text": en_table,
                "title": title,
                "url": abs_path,
                "type": "table",
                "table_index": t_idx,
                "batch_id": batch_id
            })
            seen_text_hashes.add(h)

    if not to_write:
        print("Nothing new to append.")
        return

    # Write and persist registry
    append_records(args.jsonl, to_write)
    save_registry(jsonl_registry, seen_text_hashes)
    print(f"✅ Appended {len(to_write)} records → {args.jsonl}")

    # Optional FAISS update
    if args.update_faiss:
        update_faiss(args.jsonl, args.vectorstore_dir, api_key=gemini_key, extra_split=True)


if __name__ == "__main__":
    main()
