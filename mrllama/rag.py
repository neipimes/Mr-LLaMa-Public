from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import SecretStr

from .config import PenHealConfig
from .run_logging import RunLogger


class PenHealRAG:
    """Build and query a persistent textbook vector index for executor guidance."""

    def __init__(self, config: PenHealConfig, working_dir: Path, logger: RunLogger | None = None) -> None:
        self.config = config
        self.working_dir = working_dir
        self.logger = logger
        self.vectorstore_dir = (working_dir / config.rag.vectorstore_dir).resolve()
        self.meta_path = self.vectorstore_dir / "index_meta.json"

        embedding_base_url = config.llm.embedding_base_url or config.llm.base_url
        embedding_api_key = config.llm.embedding_api_key or config.llm.api_key

        embedding_kwargs: dict[str, Any] = {
            "model": config.llm.embedding_model,
            "base_url": embedding_base_url,
            "api_key": SecretStr(embedding_api_key),
            "timeout": config.llm.timeout_seconds,
            # LM Studio's OpenAI-compatible embeddings endpoint expects raw strings,
            # not token-id batches produced by LangChain's length-safe path.
            "check_embedding_ctx_length": False,
        }
        self.embeddings = OpenAIEmbeddings(**embedding_kwargs)
        self.vectorstore: Chroma | None = None

    def _resolve_sources(self) -> list[Path]:
        paths: list[Path] = []
        for source in self.config.rag.source_files:
            source_path = Path(source)
            if not source_path.is_absolute():
                source_path = (self.working_dir / source_path).resolve()
            paths.append(source_path)
        return paths

    def _index_fingerprint(self, source_paths: list[Path]) -> str:
        digest = hashlib.sha256()
        digest.update(f"chunk_size={self.config.rag.chunk_size}".encode("utf-8"))
        digest.update(f"chunk_overlap={self.config.rag.chunk_overlap}".encode("utf-8"))
        digest.update(f"embedding_model={self.config.llm.embedding_model}".encode("utf-8"))

        for path in sorted(source_paths, key=lambda p: str(p)):
            digest.update(str(path).encode("utf-8"))
            if path.exists():
                stats = path.stat()
                digest.update(str(stats.st_size).encode("utf-8"))
                digest.update(str(int(stats.st_mtime)).encode("utf-8"))
            else:
                digest.update(b"missing")
        return digest.hexdigest()

    def _read_existing_fingerprint(self) -> str | None:
        if not self.meta_path.exists():
            return None
        try:
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            return meta.get("fingerprint")
        except Exception:  # noqa: BLE001
            return None

    def _write_meta(self, fingerprint: str, source_paths: list[Path], chunk_count: int) -> None:
        payload = {
            "fingerprint": fingerprint,
            "embedding_model": self.config.llm.embedding_model,
            "chunk_size": self.config.rag.chunk_size,
            "chunk_overlap": self.config.rag.chunk_overlap,
            "source_files": [str(path) for path in source_paths],
            "chunk_count": chunk_count,
        }
        self.meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _load_documents(self, source_paths: list[Path]):
        documents = []
        missing: list[str] = []

        for path in source_paths:
            if not path.exists():
                missing.append(str(path))
                continue

            suffix = path.suffix.lower()
            try:
                if suffix == ".pdf":
                    loaded = PyPDFLoader(str(path)).load()
                else:
                    loaded = TextLoader(str(path), encoding="utf-8").load()

                # Validate loaded documents contain valid text
                for doc in loaded:
                    if not isinstance(doc.page_content, str):
                        raise ValueError(
                            f"Invalid document content from {path}: "
                            f"expected string, got {type(doc.page_content).__name__}"
                        )
                    if not doc.page_content.strip():
                        # Skip empty documents
                        continue
                    doc.metadata["source"] = str(path)
                    documents.append(doc)
            except Exception as e:
                msg = f"Error loading {path}: {e}"
                if self.logger:
                    self.logger.log_event("rag_load_error", file=str(path), error=msg)
                raise ValueError(msg)

        return documents, missing

    def _build_vectorstore(self, source_paths: list[Path], fingerprint: str) -> dict[str, Any]:
        documents, missing = self._load_documents(source_paths)
        if not documents:
            raise ValueError(
                "No readable RAG source files were found. "
                f"Checked: {[str(path) for path in source_paths]}"
            )

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.rag.chunk_size,
            chunk_overlap=self.config.rag.chunk_overlap,
        )
        chunks = splitter.split_documents(documents)

        # Validate that chunks contain valid text, not tokenized data
        for chunk in chunks:
            content = chunk.page_content
            if isinstance(content, list):
                # Document content should be a string, not a list of tokens
                raise ValueError(
                    f"Invalid chunk content: expected string, got {type(content).__name__}. "
                    "This suggests the source documents are tokenized or corrupted."
                )
            if not isinstance(content, str) or not content.strip():
                raise ValueError(
                    f"Invalid chunk: empty or non-string content of type {type(content).__name__}"
                )

        for index, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = index
            if self.logger:
                self.logger.log_event(
                    "rag_chunk_indexed",
                    chunk_index=index,
                    source=str(chunk.metadata.get("source", "unknown")),
                    page=chunk.metadata.get("page"),
                    text_preview_80=str(chunk.page_content).strip()[:80],
                )

        self.vectorstore_dir.mkdir(parents=True, exist_ok=True)
        vectorstore = Chroma(
            collection_name=self.config.rag.collection_name,
            persist_directory=str(self.vectorstore_dir),
            embedding_function=self.embeddings,
        )
        vectorstore.add_documents(chunks)
        self.vectorstore = vectorstore

        self._write_meta(fingerprint=fingerprint, source_paths=source_paths, chunk_count=len(chunks))

        return {
            "rebuilt": True,
            "chunk_count": len(chunks),
            "source_count": len(source_paths),
            "missing_sources": missing,
            "vectorstore_dir": str(self.vectorstore_dir),
        }

    def ensure_index(self, force_rebuild: bool = False) -> dict[str, Any]:
        if not self.config.rag.enabled:
            return {"enabled": False, "status": "disabled"}

        source_paths = self._resolve_sources()
        fingerprint = self._index_fingerprint(source_paths)
        existing_fingerprint = self._read_existing_fingerprint()

        should_rebuild = force_rebuild or self.config.rag.force_rebuild or self.config.rag.rebuild_on_start
        if not should_rebuild:
            should_rebuild = existing_fingerprint != fingerprint

        if should_rebuild and self.vectorstore_dir.exists():
            shutil.rmtree(self.vectorstore_dir, ignore_errors=True)

        if should_rebuild:
            try:
                status = self._build_vectorstore(source_paths=source_paths, fingerprint=fingerprint)
                status["enabled"] = True
                status["status"] = "rebuilt"
                if self.logger:
                    self.logger.log_event("rag_index_ready", status=status)
                return status
            except Exception as e:
                error_msg = f"Failed to build RAG index: {e}"
                if self.logger:
                    self.logger.log_event("rag_index_build_failed", error=error_msg)
                raise

        self.vectorstore_dir.mkdir(parents=True, exist_ok=True)
        try:
            self.vectorstore = Chroma(
                collection_name=self.config.rag.collection_name,
                persist_directory=str(self.vectorstore_dir),
                embedding_function=self.embeddings,
            )
            # Validate vectorstore is accessible by checking collection info
            if self.vectorstore._collection is None:
                raise ValueError("Vectorstore collection is empty or inaccessible")
            status = {
                "enabled": True,
                "status": "ready",
                "rebuilt": False,
                "vectorstore_dir": str(self.vectorstore_dir),
            }
            if self.logger:
                self.logger.log_event("rag_index_ready", status=status)
            return status
        except Exception as e:
            error_msg = f"Failed to load existing RAG index: {e}"
            if self.logger:
                self.logger.log_event(
                    "rag_index_load_failed",
                    error=error_msg,
                    action="will_force_rebuild",
                )
            # Clear corrupted vectorstore and rebuild
            if self.vectorstore_dir.exists():
                shutil.rmtree(self.vectorstore_dir, ignore_errors=True)
            self.vectorstore = None
            # Recursive call with force_rebuild to recover from corruption
            return self.ensure_index(force_rebuild=True)

    def retrieve(self, query: str, k: int | None = None) -> list[dict[str, Any]]:
        if not self.config.rag.enabled:
            return []

        if self.vectorstore is None:
            self.ensure_index(force_rebuild=False)

        if self.vectorstore is None:
            return []

        top_k = k or self.config.rag.top_k
        results: list[dict[str, Any]] = []
        if self.logger:
            self.logger.log_event("rag_retrieve_start", query=query, top_k=top_k)

        score_threshold = self.config.rag.score_threshold
        try:
            pairs: list[tuple[Any, float]] = self.vectorstore.similarity_search_with_relevance_scores(
                query,
                k=top_k,
            )
            for doc, score in pairs:
                if score_threshold is not None and score < score_threshold:
                    continue
                results.append(
                    {
                        "text": doc.page_content,
                        "score": float(score),
                        "metadata": doc.metadata,
                    }
                )
        except Exception as e:  # noqa: BLE001
            error_str = str(e)
            # Detect corrupt vectorstore: embedding endpoint received tokenized data instead of strings
            if "'input' field must be a string or an array of strings" in error_str:
                if self.logger:
                    self.logger.log_event(
                        "rag_vectorstore_corrupted",
                        error=error_str,
                        action="clearing_and_rebuilding",
                    )
                # Clear corrupted vectorstore and rebuild
                if self.vectorstore_dir.exists():
                    shutil.rmtree(self.vectorstore_dir, ignore_errors=True)
                self.vectorstore = None
                # Force rebuild with fresh data
                rebuild_result = self.ensure_index(force_rebuild=True)
                if self.logger:
                    self.logger.log_event("rag_vectorstore_rebuilt", rebuild_result=rebuild_result)
                # Retry the query after rebuild
                if self.vectorstore is not None:
                    try:
                        retry_pairs_raw = self.vectorstore.similarity_search_with_relevance_scores(
                            query,
                            k=top_k,
                        )
                        retry_pairs: list[tuple[Any, float]] = list(retry_pairs_raw)
                        for doc, score in retry_pairs:
                            if score_threshold is not None and score < score_threshold:
                                continue
                            results.append(
                                {
                                    "text": doc.page_content,
                                    "score": float(score),
                                    "metadata": doc.metadata,
                                }
                            )
                    except Exception:  # noqa: BLE001
                        # Fallback: return empty results if retry fails
                        if self.logger:
                            self.logger.log_event("rag_retrieve_failed_after_rebuild", query=query)
                        results = []
            else:
                # For other errors, try fallback search without relevance scores
                try:
                    docs = self.vectorstore.similarity_search(query, k=top_k)
                    for doc in docs:
                        results.append(
                            {
                                "text": doc.page_content,
                                "score": None,
                                "metadata": doc.metadata,
                            }
                        )
                except Exception:  # noqa: BLE001
                    if self.logger:
                        self.logger.log_event("rag_retrieve_failed", query=query, error=error_str)

        if self.logger:
            self.logger.log_event("rag_retrieve_complete", query=query, result_count=len(results))
            for index, item in enumerate(results, start=1):
                metadata = item.get("metadata", {})
                self.logger.log_rag_retrieval_item(
                    result_index=index,
                    chunk_index=metadata.get("chunk_index", "NA"),
                    source=str(metadata.get("source", "unknown")),
                    page=metadata.get("page"),
                    score=item.get("score"),
                    text_preview_80=str(item.get("text", "")).strip()[:80],
                )

        return results
