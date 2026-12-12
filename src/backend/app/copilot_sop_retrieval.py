from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SOURCE_CSV_PATH = PROJECT_ROOT / "data" / "raw" / "sop_knowledge.csv"
ARTIFACT_PATH = (
    PROJECT_ROOT / "data" / "artifacts" / "approved_sop_index_v1.npz"
)
MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "artifacts" / "approved_sop_index_v1.json"
)

EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
VECTOR_DIMENSION = 384
EXPECTED_APPROVED_RECORD_COUNT = 32
ARTIFACT_SCHEMA_VERSION = 1
VECTOR_DTYPE = "float32"
NORMALIZATION_METHOD = "sentence-transformers-encode-normalize-embeddings"
SIMILARITY_METRIC = "cosine"

# These hashes are release-controlled trust anchors, not values read from the
# replaceable artifact manifest.
TRUSTED_ARTIFACT_SHA256 = (
    "f7a4958c826509e6aa71af2570e85be18269e4a73fcb544dc5b34648df13d29e"
)
TRUSTED_MANIFEST_SHA256 = (
    "36e3e6d9a6c65cad28c2bd7da6cd09d498af270cb8536eef568233676e7fc3cf"
)

SOURCE_COLUMNS = (
    "document_id",
    "title",
    "section",
    "text",
    "version",
    "owner",
    "approval_status",
    "exception_category",
    "content_origin",
)
REQUIRED_TEXT_FIELDS = (
    "document_id",
    "title",
    "section",
    "text",
    "version",
    "owner",
    "approval_status",
    "content_origin",
)
ALLOWED_APPROVAL_STATUSES = {"approved", "draft", "retired"}


class SOPArtifactError(RuntimeError):
    """Raised when the trusted SOP retrieval artifact cannot be used safely."""


@dataclass(frozen=True)
class SOPIndex:
    vectors: np.ndarray
    records: tuple[dict[str, str | None], ...]
    record_ids: tuple[str, ...]


@dataclass(frozen=True)
class SOPArtifactBuildResult:
    artifact_sha256: str
    manifest_sha256: str
    source_sha256: str
    approved_rows_sha256: str
    approved_record_count: int


@lru_cache(maxsize=1)
def get_local_embedding_model() -> SentenceTransformer:
    try:
        model = SentenceTransformer(
            EMBEDDING_MODEL_ID,
            revision=EMBEDDING_MODEL_REVISION,
            local_files_only=True,
            device="cpu",
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise SOPArtifactError(
            "The pinned SOP embedding model is unavailable locally."
        ) from error

    if model.get_embedding_dimension() != VECTOR_DIMENSION:
        raise SOPArtifactError(
            "The local SOP embedding model has an unexpected dimension."
        )
    return model


def build_sop_artifact(
    source_csv_path: Path,
    artifact_path: Path,
    manifest_path: Path,
    *,
    model: Any | None = None,
) -> SOPArtifactBuildResult:
    """Build a deterministic artifact from the source CSV; never accesses Chroma."""
    source_csv_path = Path(source_csv_path)
    artifact_path = Path(artifact_path)
    manifest_path = Path(manifest_path)
    if artifact_path.resolve() == manifest_path.resolve():
        raise SOPArtifactError("Artifact and manifest paths must be different.")

    try:
        source_bytes = source_csv_path.read_bytes()
        source_data = pd.read_csv(
            io.BytesIO(source_bytes),
            dtype=str,
            keep_default_na=False,
        )
    except (OSError, pd.errors.ParserError, UnicodeError) as error:
        raise SOPArtifactError("The SOP source CSV cannot be read.") from error

    all_records = _validated_source_records(source_data)
    approved_records = _approved_records(all_records)
    if len(approved_records) != EXPECTED_APPROVED_RECORD_COUNT:
        raise SOPArtifactError(
            "The SOP source must contain exactly 32 approved sections."
        )

    encoder = model if model is not None else get_local_embedding_model()
    if encoder.get_embedding_dimension() != VECTOR_DIMENSION:
        raise SOPArtifactError("The embedding model dimension is invalid.")

    documents = [_document_text(record) for record in approved_records]
    try:
        encoded = encoder.encode(
            documents,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise SOPArtifactError("SOP document embedding failed.") from error

    vectors = _validated_vectors(
        encoded,
        expected_rows=len(approved_records),
        expected_dimension=VECTOR_DIMENSION,
        expected_dtype=None,
    )
    record_ids = tuple(_record_id(record) for record in approved_records)
    vectors_bytes = _serialize_vectors(vectors, record_ids)
    vectors_sha256 = _sha256(vectors_bytes)
    approved_digest = _approved_rows_digest(approved_records)
    manifest = {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "source_csv_sha256": _sha256(source_bytes),
        "approved_rows_sha256": approved_digest,
        "approved_record_count": len(approved_records),
        "model_id": EMBEDDING_MODEL_ID,
        "model_revision": EMBEDDING_MODEL_REVISION,
        "vector_dimension": VECTOR_DIMENSION,
        "vector_dtype": VECTOR_DTYPE,
        "normalization_method": NORMALIZATION_METHOD,
        "similarity_metric": SIMILARITY_METRIC,
        "vectors_sha256": vectors_sha256,
        "records": approved_records,
    }
    manifest_bytes = _canonical_json_bytes(manifest)

    _atomic_write(artifact_path, vectors_bytes)
    _atomic_write(manifest_path, manifest_bytes)
    return SOPArtifactBuildResult(
        artifact_sha256=vectors_sha256,
        manifest_sha256=_sha256(manifest_bytes),
        source_sha256=manifest["source_csv_sha256"],
        approved_rows_sha256=approved_digest,
        approved_record_count=len(approved_records),
    )


def load_sop_artifact(
    sop_data: pd.DataFrame,
    *,
    source_csv_path: Path = SOURCE_CSV_PATH,
    artifact_path: Path = ARTIFACT_PATH,
    manifest_path: Path = MANIFEST_PATH,
    trusted_artifact_sha256: str | None = None,
    trusted_manifest_sha256: str | None = None,
) -> SOPIndex:
    """Load and validate a release-trusted artifact against current SOP rows."""
    expected_artifact_hash = (
        trusted_artifact_sha256 or TRUSTED_ARTIFACT_SHA256
    )
    expected_manifest_hash = (
        trusted_manifest_sha256 or TRUSTED_MANIFEST_SHA256
    )
    if not _is_sha256(expected_artifact_hash) or not _is_sha256(
        expected_manifest_hash
    ):
        raise SOPArtifactError("Trusted SOP artifact hashes are not configured.")

    try:
        source_hash = _sha256(Path(source_csv_path).read_bytes())
        artifact_bytes = Path(artifact_path).read_bytes()
        manifest_bytes = Path(manifest_path).read_bytes()
    except OSError as error:
        raise SOPArtifactError("A required SOP retrieval file is missing.") from error

    if _sha256(artifact_bytes) != expected_artifact_hash:
        raise SOPArtifactError("The SOP vector artifact hash is not trusted.")
    if _sha256(manifest_bytes) != expected_manifest_hash:
        raise SOPArtifactError("The SOP manifest hash is not trusted.")

    try:
        manifest = json.loads(manifest_bytes)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise SOPArtifactError("The SOP manifest is malformed.") from error
    if not isinstance(manifest, dict):
        raise SOPArtifactError("The SOP manifest must be a JSON object.")

    _validate_manifest(manifest, source_hash, sop_data)
    approved = _approved_records(_validated_source_records(sop_data))
    if len(approved) != EXPECTED_APPROVED_RECORD_COUNT:
        raise SOPArtifactError(
            "The current SOP dataset does not contain 32 approved sections."
        )
    expected_record_ids = tuple(_record_id(record) for record in approved)

    if manifest.get("vectors_sha256") != expected_artifact_hash:
        raise SOPArtifactError("The manifest does not match the vector artifact.")

    try:
        with np.load(io.BytesIO(artifact_bytes), allow_pickle=False) as archive:
            if set(archive.files) != {"record_ids", "vectors"}:
                raise SOPArtifactError("The NPZ contains unexpected arrays.")
            vectors = archive["vectors"]
            archived_ids = archive["record_ids"]
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        if isinstance(error, SOPArtifactError):
            raise
        raise SOPArtifactError("The SOP vector artifact is malformed.") from error

    if archived_ids.ndim != 1 or archived_ids.dtype.kind != "U":
        raise SOPArtifactError("The artifact record IDs are invalid.")
    if tuple(str(value) for value in archived_ids.tolist()) != expected_record_ids:
        raise SOPArtifactError("The artifact SOP IDs do not match the source.")
    if int(manifest.get("approved_record_count", -1)) != len(approved):
        raise SOPArtifactError("The artifact SOP record count is invalid.")
    if manifest.get("records") != approved:
        raise SOPArtifactError("Artifact SOP metadata differs from the source.")

    validated_vectors = _validated_vectors(
        vectors,
        expected_rows=len(approved),
        expected_dimension=VECTOR_DIMENSION,
        expected_dtype=np.dtype(np.float32),
    )
    validated_vectors.setflags(write=False)
    return SOPIndex(
        vectors=validated_vectors,
        records=tuple(approved),
        record_ids=expected_record_ids,
    )


def retrieve_sop_matches(
    query: str,
    sop_data: pd.DataFrame,
    *,
    top_k: int = 5,
    source_csv_path: Path = SOURCE_CSV_PATH,
    artifact_path: Path = ARTIFACT_PATH,
    manifest_path: Path = MANIFEST_PATH,
    trusted_artifact_sha256: str | None = None,
    trusted_manifest_sha256: str | None = None,
    model: Any | None = None,
) -> list[dict[str, Any]]:
    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")
    if top_k < 1 or top_k > 20:
        raise ValueError("top_k must be between 1 and 20.")

    index = load_sop_artifact(
        sop_data,
        source_csv_path=source_csv_path,
        artifact_path=artifact_path,
        manifest_path=manifest_path,
        trusted_artifact_sha256=trusted_artifact_sha256,
        trusted_manifest_sha256=trusted_manifest_sha256,
    )
    encoder = model if model is not None else get_local_embedding_model()
    if encoder.get_embedding_dimension() != VECTOR_DIMENSION:
        raise SOPArtifactError("The query embedding model dimension is invalid.")
    try:
        query_vectors = encoder.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise SOPArtifactError("The SOP query embedding failed.") from error

    query_vector = _validated_vectors(
        query_vectors,
        expected_rows=1,
        expected_dimension=VECTOR_DIMENSION,
        expected_dtype=None,
    )[0]
    similarities = index.vectors @ query_vector
    if not np.isfinite(similarities).all():
        raise SOPArtifactError("SOP similarity scores are invalid.")
    similarities = np.clip(similarities, -1.0, 1.0)
    order = np.lexsort((np.asarray(index.record_ids), -similarities))

    results = []
    for selected_index in order[:top_k]:
        record = index.records[int(selected_index)]
        metadata = {
            key: record[key]
            for key in SOURCE_COLUMNS
            if key != "text"
        }
        results.append({
            "content": _document_text(record),
            "metadata": metadata,
            "distance": float(1.0 - similarities[selected_index]),
        })
    return results


def _validate_manifest(
    manifest: Mapping[str, Any],
    source_hash: str,
    sop_data: pd.DataFrame,
) -> None:
    expected_values = {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "model_id": EMBEDDING_MODEL_ID,
        "model_revision": EMBEDDING_MODEL_REVISION,
        "vector_dimension": VECTOR_DIMENSION,
        "vector_dtype": VECTOR_DTYPE,
        "normalization_method": NORMALIZATION_METHOD,
        "similarity_metric": SIMILARITY_METRIC,
    }
    for key, expected in expected_values.items():
        if manifest.get(key) != expected:
            raise SOPArtifactError(f"SOP manifest field '{key}' is invalid.")
    if manifest.get("source_csv_sha256") != source_hash:
        raise SOPArtifactError("The SOP source CSV hash does not match.")

    records = _approved_records(_validated_source_records(sop_data))
    if manifest.get("approved_rows_sha256") != _approved_rows_digest(records):
        raise SOPArtifactError("Approved SOP source rows have changed.")
    if manifest.get("approved_record_count") != len(records):
        raise SOPArtifactError("The approved SOP record count has changed.")


def _validated_source_records(
    sop_data: pd.DataFrame,
) -> list[dict[str, str | None]]:
    if tuple(sop_data.columns) != SOURCE_COLUMNS:
        raise SOPArtifactError("The SOP dataset schema is invalid.")

    records: list[dict[str, str | None]] = []
    seen_keys: set[tuple[str, str]] = set()
    for raw_record in sop_data.to_dict(orient="records"):
        record = {
            field: _normalize_source_value(field, value)
            for field, value in raw_record.items()
        }
        if any(
            not isinstance(record[field], str) or not record[field].strip()
            for field in REQUIRED_TEXT_FIELDS
        ):
            raise SOPArtifactError("A SOP row has missing required values.")
        approval_status = record["approval_status"]
        if not isinstance(approval_status, str) or approval_status.strip().casefold() not in (
            ALLOWED_APPROVAL_STATUSES
        ):
            raise SOPArtifactError("A SOP approval status is invalid.")
        document_id = record["document_id"]
        section = record["section"]
        if not isinstance(document_id, str) or not isinstance(section, str):
            raise SOPArtifactError("A SOP document/section ID is invalid.")
        key = (document_id, section)
        if key in seen_keys:
            raise SOPArtifactError("SOP document/section IDs are duplicated.")
        seen_keys.add(key)
        records.append(record)
    return records


def _normalize_source_value(field: str, value: Any) -> str | None:
    if pd.isna(value):
        return None
    normalized = str(value)
    if field == "exception_category" and not normalized.strip():
        return None
    return normalized


def _approved_records(
    records: list[dict[str, str | None]],
) -> list[dict[str, str | None]]:
    approved = [
        record
        for record in records
        if isinstance(record["approval_status"], str)
        and record["approval_status"].strip().casefold() == "approved"
    ]
    return sorted(
        approved,
        key=lambda record: (record["document_id"], record["section"]),
    )


def _approved_rows_digest(records: list[dict[str, str | None]]) -> str:
    return _sha256(_canonical_json_bytes(records))


def _record_id(record: Mapping[str, Any]) -> str:
    return json.dumps(
        [record["document_id"], record["section"]],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _document_text(record: Mapping[str, Any]) -> str:
    return (
        f"Title: {record['title']}\n"
        f"Section: {record['section']}\n"
        f"Content: {record['text']}"
    )


def _validated_vectors(
    vectors: Any,
    *,
    expected_rows: int,
    expected_dimension: int,
    expected_dtype: np.dtype[Any] | None,
) -> np.ndarray:
    matrix = np.asarray(vectors)
    if matrix.shape != (expected_rows, expected_dimension):
        raise SOPArtifactError("SOP vector dimensions are invalid.")
    if expected_dtype is not None and matrix.dtype != expected_dtype:
        raise SOPArtifactError("SOP vector dtype is invalid.")
    if matrix.dtype.kind != "f" or not np.isfinite(matrix).all():
        raise SOPArtifactError("SOP vectors contain invalid values.")
    if expected_dtype is None:
        matrix = matrix.astype(np.float32, copy=False)
    norms = np.linalg.norm(matrix.astype(np.float64), axis=1)
    if not np.allclose(norms, 1.0, rtol=0.0, atol=1e-4):
        raise SOPArtifactError("SOP vectors are not normalized.")
    return matrix


def _serialize_vectors(
    vectors: np.ndarray,
    record_ids: tuple[str, ...],
) -> bytes:
    arrays = {
        "record_ids.npy": np.asarray(record_ids, dtype=np.str_),
        "vectors.npy": np.asarray(vectors, dtype=np.float32),
    }
    output = io.BytesIO()
    with zipfile.ZipFile(
        output,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as archive:
        for filename, array in arrays.items():
            array_buffer = io.BytesIO()
            np.save(array_buffer, array, allow_pickle=False)
            info = zipfile.ZipInfo(
                filename,
                date_time=(1980, 1, 1, 0, 0, 0),
            )
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o600 << 16
            archive.writestr(
                info,
                array_buffer.getvalue(),
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            )
    return output.getvalue()


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _atomic_write(path: Path, contents: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = temporary_file.name
            temporary_file.write(contents)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, path)
    except OSError as error:
        if temporary_path is not None:
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass
        raise SOPArtifactError("A SOP retrieval artifact could not be written.") from error


def _sha256(contents: bytes) -> str:
    return hashlib.sha256(contents).hexdigest()


def _is_sha256(value: str) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )
