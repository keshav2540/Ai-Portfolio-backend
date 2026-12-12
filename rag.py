import math
import os
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
from pymongo import ASCENDING
import embeddings as embedding
import store

load_dotenv()

COLLECTION_NAME = "resume_knowledge"

_has_indexed_cache: Optional[bool] = None
_chunks_cache: Optional[List[Dict[str, Any]]] = None


def _get_collection():
    """Returns the MongoDB collection storing resume chunks and embeddings."""
    if store.resume_chunks is not None:
        return store.resume_chunks
    if store._db is not None:
        return store._db[COLLECTION_NAME]
    return None


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    """Computes cosine similarity between two equal-length vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    return (dot / denom) if denom > 0.0 else 0.0


def _load_chunks(force_refresh: bool = False) -> List[Dict[str, Any]]:
    """Loads indexed resume chunks from MongoDB (with in-memory caching)."""
    global _chunks_cache, _has_indexed_cache
    if os.getenv("TESTING"):
        return []

    if _chunks_cache is not None and not force_refresh:
        return _chunks_cache

    col = _get_collection()
    if col is None:
        return []

    try:
        docs = list(col.find({}, {"_id": 0}).sort("order_id", ASCENDING))
        if docs:
            _chunks_cache = docs
            _has_indexed_cache = True
        else:
            _has_indexed_cache = False
        return docs
    except Exception as e:
        print(f"[MongoDB RAG notice] Could not load resume chunks: {e}")
        return []


def init_collection(force_recreate: bool = False):
    """Ensures the MongoDB resume collection exists and optionally clears old chunks."""
    global _has_indexed_cache, _chunks_cache
    col = _get_collection()
    if col is None:
        raise RuntimeError(
            "MongoDB is not configured or reachable. Check MONGO_URI in environment."
        )

    col.create_index([("order_id", ASCENDING)])
    if force_recreate:
        col.delete_many({})
        _has_indexed_cache = False
        _chunks_cache = None


def has_indexed_data() -> bool:
    """Checks whether MongoDB already contains indexed resume chunks."""
    if os.getenv("TESTING"):
        return False

    global _has_indexed_cache
    if _has_indexed_cache is not None:
        return _has_indexed_cache

    col = _get_collection()
    if col is None:
        return False

    try:
        has_docs = col.count_documents({}, limit=1) > 0
        if has_docs:
            _has_indexed_cache = True
        return has_docs
    except Exception:
        return False


def chunk_resume(text: str) -> List[Dict[str, Any]]:
    """
    Intelligently chunks resume text into semantic units (Profile, Skills, individual Projects, Education).
    """
    chunks = []
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]

    current_section = "OVERVIEW"
    section_map: Dict[str, List[str]] = {}

    KNOWN_SECTIONS = [
        "SUMMARY",
        "FEATURED PROJECTS",
        "PROJECTS",
        "TECHNICAL SKILLS",
        "EDUCATION",
        "MORE PROJECTS",
        "TRAINING",
        "EXPERIENCE",
        "INTERESTS",
    ]

    for line in lines:
        upper = line.upper().strip()
        matched_sec = None
        for s in KNOWN_SECTIONS:
            if upper == s or upper.startswith(s + ":") or upper.startswith(s + " ("):
                matched_sec = "PROJECTS" if "PROJECTS" in s and "MORE" not in s else s
                break

        if matched_sec:
            current_section = matched_sec
            if current_section not in section_map:
                section_map[current_section] = []
            if ":" in line and line.split(":", 1)[0].upper().strip() in KNOWN_SECTIONS:
                after = line.split(":", 1)[1].strip()
                if after:
                    section_map[current_section].append(after)
        else:
            if current_section not in section_map:
                section_map[current_section] = []
            section_map[current_section].append(line)

    order_idx = 0

    # 1. Add overview / contact
    if "OVERVIEW" in section_map:
        overview_text = "\n".join(section_map["OVERVIEW"])
        chunks.append({
            "id": order_idx,
            "section": "Contact & Overview",
            "content": f"Personal Details & Contact:\n{overview_text}",
        })
        order_idx += 1

    # 2. Add summary
    if "SUMMARY" in section_map:
        chunks.append({
            "id": order_idx,
            "section": "Professional Summary",
            "content": "Professional Summary:\n" + "\n".join(section_map["SUMMARY"]),
        })
        order_idx += 1

    # 3. Add education
    if "EDUCATION" in section_map:
        chunks.append({
            "id": order_idx,
            "section": "Education & Academics",
            "content": "Education & Academics:\n" + "\n".join(section_map["EDUCATION"]),
        })
        order_idx += 1

    # 4. Add technical skills (whole block + category chunks)
    if "TECHNICAL SKILLS" in section_map:
        all_skills = "\n".join(section_map["TECHNICAL SKILLS"])
        chunks.append({
            "id": order_idx,
            "section": "Technical Skills Overview",
            "content": f"Technical Skills:\n{all_skills}",
        })
        order_idx += 1

        for skill_line in section_map["TECHNICAL SKILLS"]:
            if ":" in skill_line:
                category, items = skill_line.split(":", 1)
                chunks.append({
                    "id": order_idx,
                    "section": f"Skills - {category.strip()}",
                    "content": f"{category.strip()} Skills: {items.strip()}",
                })
                order_idx += 1

    # 5. Add individual projects
    if "PROJECTS" in section_map:
        current_proj_title = ""
        current_proj_lines = []

        for p_line in section_map["PROJECTS"]:
            if not p_line.startswith("-") and not p_line.startswith("•") and not p_line.startswith("Live:") and not p_line.startswith("Technologies:"):
                if current_proj_title and current_proj_lines:
                    chunks.append({
                        "id": order_idx,
                        "section": f"Project: {current_proj_title}",
                        "content": f"Project: {current_proj_title}\n" + "\n".join(current_proj_lines),
                    })
                    order_idx += 1
                    current_proj_lines = []
                current_proj_title = p_line
            else:
                current_proj_lines.append(p_line)

        if current_proj_title:
            chunks.append({
                "id": order_idx,
                "section": f"Project: {current_proj_title}",
                "content": f"Project: {current_proj_title}\n" + "\n".join(current_proj_lines),
            })
            order_idx += 1

    # 6. Add remaining sections (Interests, Experience, Training, More Projects, etc.)
    for sec_name, sec_lines in section_map.items():
        if sec_name not in ["OVERVIEW", "SUMMARY", "EDUCATION", "TECHNICAL SKILLS", "PROJECTS"]:
            chunks.append({
                "id": order_idx,
                "section": sec_name.title(),
                "content": f"{sec_name.title()}:\n" + "\n".join(sec_lines),
            })
            order_idx += 1

    return chunks


def ingest_resume_text(raw_text: str) -> int:
    """
    Takes raw resume text, chunks it, generates Gemini embeddings, and stores them in MongoDB.
    Returns the count of chunks indexed.
    """
    global _has_indexed_cache, _chunks_cache
    chunks = chunk_resume(raw_text)

    if not chunks:
        raise ValueError("Could not extract any chunks from resume text.")

    col = _get_collection()
    if col is None:
        raise RuntimeError(
            "MongoDB is not configured or reachable. Check MONGO_URI in environment."
        )

    print(f"[RAG] Generating embeddings for {len(chunks)} resume chunks...")
    docs = []
    for item in chunks:
        vec = embedding.get_embedding(item["content"])
        docs.append({
            "order_id": item["id"],
            "section": item["section"],
            "content": item["content"],
            "vector": vec,
        })

    col.create_index([("order_id", ASCENDING)])
    col.delete_many({})
    col.insert_many(docs)

    _chunks_cache = [
        {k: v for k, v in d.items() if k != "_id"} for d in docs
    ]
    _has_indexed_cache = True
    print(f"[RAG] Successfully stored {len(docs)} knowledge chunks in MongoDB.")
    return len(docs)


def query_relevant_chunks(query: str, top_k: int = 5) -> List[str]:
    """Computes cosine similarity against MongoDB-stored embeddings and returns top_k chunks."""
    if not has_indexed_data():
        return []

    docs = _load_chunks()
    if not docs:
        return []

    query_vector = embedding.get_embedding(query)
    scored = []
    for doc in docs:
        content = doc.get("content", "")
        vec = doc.get("vector") or []
        if content:
            score = _cosine_similarity(query_vector, vec)
            scored.append((score, doc.get("order_id", 0), content))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [content for _, _, content in scored[:top_k]]


def get_all_indexed_resume() -> str:
    """
    Reconstructs the full resume context from MongoDB.
    Allows the application to work completely independently of resume.txt.
    """
    if not has_indexed_data():
        return ""

    docs = _load_chunks()
    unique_contents = []
    seen = set()
    for doc in docs:
        content = doc.get("content", "")
        if content and content not in seen:
            seen.add(content)
            unique_contents.append(content)

    return "\n\n".join(unique_contents)
