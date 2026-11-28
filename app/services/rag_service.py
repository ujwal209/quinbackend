import asyncio
import hashlib
import io
import logging
from pathlib import PurePath
from time import monotonic
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile
import httpx
from datetime import datetime, timedelta, timezone
from anyio import move_on_after
from bson import ObjectId
from pymongo.errors import DuplicateKeyError
from fastapi import HTTPException
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from app.database import db, EMBEDDING_DIMENSIONS, VECTOR_FIELD, VECTOR_INDEX
from app.services.storage_service import assert_storage_available
from app.services.image_text import IMAGE_TYPES, ImageExtractionUnavailable, extract_image_text
from app.utils.key_router import RoundRobinKeyPool, _parse_keys

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
VOYAGE_MODELS = ("voyage-4-lite", "voyage-4", "voyage-4-large")
voyage_keys = _parse_keys("VOYAGE_API_KEYS", "VOYAGE_API_KEY")
voyage_pools = {model: RoundRobinKeyPool(f"Voyage:{model}", voyage_keys) for model in VOYAGE_MODELS}
logger = logging.getLogger(__name__)


def _chunk_text_with_pages(pages: list[dict]) -> list[dict]:
    chunks: list[dict] = []
    for page_obj in pages:
        page_num = page_obj["page"]
        text = page_obj["text"].strip()
        if not text:
            continue

        start = 0
        while start < len(text):
            end = min(start + CHUNK_SIZE, len(text))
            slice_text = text[start:end].strip()
            if slice_text:
                chunks.append(
                    {
                        "page": page_num,
                        "extraction_method": page_obj.get("method", "pypdf"),
                        "text": slice_text,
                    }
                )
            if end == len(text):
                break
            start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


class EmbeddingUnavailable(RuntimeError):
    pass


async def embed_texts(texts: list[str], is_query: bool = False) -> list[list[float]]:
    vectors = []
    if not texts:
        return vectors
    if not voyage_keys:
        raise EmbeddingUnavailable("Voyage credentials are not configured.")
    async with httpx.AsyncClient(timeout=httpx.Timeout(14, connect=4)) as client:
        for offset in range(0, len(texts), 64):
            batch = texts[offset:offset + 64]
            result = None
            for model, pool in voyage_pools.items():
                for _ in range(min(2, pool.size)):
                    try:
                        key = await pool.get_key()
                    except RuntimeError:
                        break
                    try:
                        response = await client.post(
                            "https://api.voyageai.com/v1/embeddings",
                            headers={"Authorization": f"Bearer {key}"},
                            json={"model": model, "input": batch, "input_type": "query" if is_query else "document",
                                  "output_dimension": EMBEDDING_DIMENSIONS},
                        )
                        if response.status_code == 429:
                            await pool.mark_rate_limited(key, response.headers.get("Retry-After"))
                            continue
                        response.raise_for_status()
                        entries = sorted(response.json()["data"], key=lambda entry: entry["index"])
                        result = [entry["embedding"] for entry in entries]
                        if [entry["index"] for entry in entries] != list(range(len(batch))) or any(
                            len(vector) != EMBEDDING_DIMENSIONS for vector in result
                        ):
                            result = None
                            raise ValueError("Incomplete Voyage embeddings.")
                    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                        result = None
                        logger.warning("voyage_embedding_failed model=%s type=%s", model, type(exc).__name__)
                        continue
                    break
                if result is not None:
                    break
            if result is None:
                raise EmbeddingUnavailable("Voyage indexing is temporarily unavailable. Try again shortly.")
            vectors.extend(result)
    return vectors


def _read_pdf(file_bytes: bytes):
    reader = PdfReader(io.BytesIO(file_bytes))
    extracted = []
    for number, page in enumerate(reader.pages, 1):
        try:
            value = (page.extract_text() or "").strip()
        except Exception:
            logger.info("pdf_page_text_unreadable page=%s", number)
            continue
        if value:
            extracted.append({"page": number, "text": value, "method": "pypdf"})
    return len(reader.pages), extracted


def _extract_document(file_type: str, data: bytes):
    if file_type == "pdf":
        return _read_pdf(data)
    if file_type == "docx":
        with ZipFile(io.BytesIO(data)) as archive:
            entry = archive.getinfo("word/document.xml")
            if entry.file_size > 4 * 1024 * 1024:
                return 0, []
            root = ElementTree.fromstring(archive.read(entry))
        namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        text = "\n".join("".join(node.text or "" for node in paragraph.iter(namespace + "t"))
                         for paragraph in root.iter(namespace + "p"))
    elif file_type in {"txt", "md", "csv", "tsv", "json", "log"}:
        text = data.decode("utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")
        if "\x00" in text:
            return 0, []
    else:
        return 0, []
    text = text.strip()
    return (1, [{"page": 1, "text": text, "method": file_type}]) if text else (0, [])


async def ingest_document(
    user_id: str,
    filename: str,
    file_bytes: bytes,
    role: str = "Notes",
    folder_id: str | None = None,
) -> dict:
    """Index a file once per account, including concurrent identical uploads."""
    file_type = "pdf" if file_bytes.lstrip().startswith(b"%PDF-") else PurePath(filename).suffix.lower().lstrip(".")
    file_hash = hashlib.sha256(file_bytes).hexdigest()
    documents = db["documents"]
    fingerprint = {"user_id": user_id, "file_hash": file_hash}

    def duplicate(doc: dict) -> dict:
        logger.info("document_upload_deduplicated document_id=%s status=%s", doc["_id"], doc.get("status", "ready"))
        return {
            "id": str(doc["_id"]), "title": doc["title"],
            "role": doc.get("role", role), "folder_id": doc.get("folder_id"),
            "pages": doc.get("pages", 0), "ocr_pages": doc.get("ocr_pages", 0),
            "unreadable_pages": doc.get("unreadable_pages", 0),
            "chunks_indexed": doc.get("chunk_count", 0), "status": doc.get("status", "ready"),
            "already_exists": True,
            "file_type": doc.get("file_type"),
        }

    stale_before = datetime.now(timezone.utc) - timedelta(minutes=5)
    retryable = [{"status": "failed"}, {"status": "processing", "updated_at": {"$lt": stale_before}}]
    if file_type in IMAGE_TYPES:
        retryable.append({"status": "stored", "image_extraction_attempted": {"$ne": True}})
    existing = await documents.find_one(fingerprint, {"original": 0})
    retry_image = existing and file_type in IMAGE_TYPES and existing.get("status") == "stored" and not existing.get("image_extraction_attempted")
    updated = existing.get("updated_at") if existing else None
    stale = existing and existing.get("status") == "processing" and updated and updated.replace(tzinfo=timezone.utc) < stale_before
    if existing and existing.get("status") != "failed" and not retry_image and not stale:
        return duplicate(existing)

    document_id = existing["_id"] if existing else ObjectId(hashlib.sha256(f"{user_id}:{file_hash}".encode()).digest()[:12])
    if not existing:
        await assert_storage_available(user_id, len(file_bytes))
    now = datetime.now(timezone.utc)
    doc_record = {
        "_id": document_id,
        "user_id": user_id,
        "folder_id": folder_id,
        "file_hash": file_hash,
        "title": filename,
        "file_type": file_type,
        "original": file_bytes,
        "has_original": True,
        "role": role,
        "size_bytes": len(file_bytes),
        "pages": 0,
        "status": "processing",
        "selected": True,
        "created_at": now,
        "updated_at": now,
    }
    doc_id = str(document_id)
    try:
        await documents.insert_one(doc_record)
    except DuplicateKeyError:
        existing = await documents.find_one({"_id": document_id, **fingerprint}, {"original": 0})
        if not existing:
            raise
        retried = await documents.replace_one(
            {"_id": document_id, **fingerprint, "$or": retryable}, doc_record
        )
        if not retried.matched_count:
            existing = await documents.find_one({"_id": document_id, **fingerprint}, {"original": 0})
            if existing:
                return duplicate(existing)
            raise HTTPException(409, "The upload changed. Please retry.")
        await db["document_chunks"].delete_many({"document_id": doc_id, "user_id": user_id})
    logger.info("document_ingestion_started document_id=%s bytes=%s", doc_id, len(file_bytes))

    try:
        extraction_started = monotonic()
        try:
            if file_type in IMAGE_TYPES:
                total_pages, extracted_pages = await extract_image_text(file_bytes)
            else:
                total_pages, extracted_pages = await asyncio.to_thread(_extract_document, file_type, file_bytes)
        except (BadZipFile, KeyError, UnicodeError, ElementTree.ParseError, PdfReadError):
            logger.info("document_text_unreadable document_id=%s type=%s", doc_id, file_type)
            total_pages, extracted_pages = 0, []
        ocr_pages_count = len(extracted_pages) if file_type in IMAGE_TYPES else 0
        unreadable_pages = total_pages - len(extracted_pages)
        chunks = _chunk_text_with_pages(extracted_pages)
        embedding_started = monotonic()
        vectors = await embed_texts([c["text"] for c in chunks], is_query=False)

        logger.info("document_index_stages extraction_ms=%d embedding_ms=%d chunks=%d",
                    (embedding_started - extraction_started) * 1000, (monotonic() - embedding_started) * 1000, len(chunks))

        chunk_docs = [
            {
                "user_id": user_id,
                "folder_id": folder_id,
                "document_id": doc_id,
                "doc_title": filename,
                "role": role,
                "page": chunk["page"],
                "extraction_method": chunk["extraction_method"],
                "text": chunk["text"],
                VECTOR_FIELD: vec,
                "created_at": now,
            }
            for chunk, vec in zip(chunks, vectors)
        ]

        if chunk_docs:
            await db["document_chunks"].insert_many(chunk_docs)
        status = "ready" if chunk_docs else "stored"
        await db["documents"].update_one(
            {"_id": ObjectId(doc_id)},
            {
                "$set": {
                    "pages": total_pages,
                    "chunk_count": len(chunk_docs),
                    "ocr_pages": ocr_pages_count,
                    "unreadable_pages": unreadable_pages,
                    "status": status,
                    "image_extraction_attempted": file_type in IMAGE_TYPES,
                    "updated_at": datetime.now(timezone.utc),
                }
            },
        )

        logger.info("document_ingestion_completed document_id=%s pages=%s chunks=%s", doc_id, total_pages, len(chunk_docs))
        return {
            "id": doc_id,
            "title": filename,
            "role": role,
            "folder_id": folder_id,
            "pages": total_pages,
            "ocr_pages": ocr_pages_count,
            "unreadable_pages": unreadable_pages,
            "chunks_indexed": len(chunk_docs),
            "status": status,
            "file_type": file_type,
        }
    except asyncio.CancelledError:
        with move_on_after(4, shield=True):
            try:
                await documents.update_one({"_id": document_id, "status": "processing"}, {"$set": {
                    "status": "failed", "error": "UploadTimeout", "updated_at": datetime.now(timezone.utc),
                }})
            except Exception as exc:
                logger.warning("document_cancel_cleanup_failed document_id=%s type=%s", doc_id, type(exc).__name__)
        raise
    except Exception as exc:
        logger.error("document_ingestion_failed document_id=%s type=%s", doc_id, type(exc).__name__)
        await db["documents"].update_one(
            {"_id": ObjectId(doc_id)},
            {
                "$set": {
                    "status": "failed",
                    "error": type(exc).__name__,
                    "updated_at": datetime.now(timezone.utc),
                }
            },
        )
        if isinstance(exc, HTTPException):
            raise
        if isinstance(exc, (EmbeddingUnavailable, ImageExtractionUnavailable)):
            raise HTTPException(503, str(exc)) from None
        if isinstance(exc, PdfReadError):
            raise HTTPException(422, "This PDF could not be read. Try an unencrypted copy.") from None
        raise HTTPException(500, "Quin could not index this file. Try again shortly.") from None


async def vector_search_notes(
    user_id: str,
    query: str,
    folder_id: str | None = None,
    document_ids: list[str] | None = None,
    top_k: int = 6,
    query_vector: list[float] | None = None,
) -> list[dict]:
    """Search only the shared Voyage 4 embedding space."""
    if document_ids == []:
        return []

    pre_filter: dict = {"user_id": {"$eq": user_id}}
    if folder_id:
        pre_filter["folder_id"] = {"$eq": folder_id}
    if document_ids:
        pre_filter["document_id"] = {"$in": document_ids}

    if not await db["document_chunks"].find_one(pre_filter, {"_id": 1}):
        return []
    pipeline = [
        {
            "$vectorSearch": {
                "index": VECTOR_INDEX,
                "path": VECTOR_FIELD,
                "queryVector": [],
                "numCandidates": top_k * 15,
                "limit": top_k,
                "filter": pre_filter,
            }
        },
        {
            "$project": {
                "_id": 0,
                "document_id": 1,
                "doc_title": 1,
                "role": 1,
                "page": 1,
                "text": 1,
                "score": {"$meta": "vectorSearchScore"},
            }
        },
    ]

    pipeline[0]["$vectorSearch"]["queryVector"] = query_vector if query_vector is not None else (await embed_texts([query], is_query=True))[0]
    return await db["document_chunks"].aggregate(pipeline).to_list(length=top_k)
