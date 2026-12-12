import builtins
import hashlib
import io
import json
import re
import sys

import chromadb
import numpy as np
import pandas as pd
import pytest
from chromadb.api.client import Client
from chromadb.api.models.Collection import Collection

from src.backend.app import copilot_sop_retrieval as retrieval
from src.backend.app import rag_engine


class FakeEmbeddingModel:
    def get_embedding_dimension(self):
        return retrieval.VECTOR_DIMENSION

    def encode(self, texts, **kwargs):
        assert kwargs["normalize_embeddings"] is True
        vectors = np.zeros((len(texts), retrieval.VECTOR_DIMENSION), dtype=np.float32)
        for row_index, text in enumerate(texts):
            match = re.search(r"SOP section (\d+)", text)
            vector_index = int(match.group(1)) if match else 0
            vectors[row_index, vector_index] = 1.0
        return vectors


def _source_rows():
    rows = []
    for index in range(32):
        rows.append({
            "document_id": f"SOP_{index:03d}",
            "title": f"Operational SOP {index}",
            "section": f"S{index}",
            "text": f"SOP section {index} operational instruction.",
            "version": "1.0",
            "owner": "Operations (synthetic)",
            "approval_status": "Approved",
            "exception_category": "" if index % 2 == 0 else "Operations",
            "content_origin": "Synthetic",
        })
    for status in ("Draft", "Retired"):
        rows.append({
            "document_id": f"SOP_{status.upper()}",
            "title": f"{status} SOP",
            "section": "S1",
            "text": "SOP section 0 should not be indexed.",
            "version": "1.0",
            "owner": "Operations (synthetic)",
            "approval_status": status,
            "exception_category": "",
            "content_origin": "Synthetic",
        })
    return rows


@pytest.fixture
def built_index(tmp_path):
    source_path = tmp_path / "sop_knowledge.csv"
    artifact_path = tmp_path / "approved_sop_index_v1.npz"
    manifest_path = tmp_path / "approved_sop_index_v1.json"
    pd.DataFrame(_source_rows()).to_csv(source_path, index=False)
    source_data = pd.read_csv(
        source_path,
        dtype=str,
        keep_default_na=False,
    )
    build_result = retrieval.build_sop_artifact(
        source_path,
        artifact_path,
        manifest_path,
        model=FakeEmbeddingModel(),
    )
    return {
        "source_path": source_path,
        "artifact_path": artifact_path,
        "manifest_path": manifest_path,
        "source_data": source_data,
        "build_result": build_result,
    }


def _load(built_index, **overrides):
    parameters = {
        "sop_data": built_index["source_data"],
        "source_csv_path": built_index["source_path"],
        "artifact_path": built_index["artifact_path"],
        "manifest_path": built_index["manifest_path"],
        "trusted_artifact_sha256": (
            built_index["build_result"].artifact_sha256
        ),
        "trusted_manifest_sha256": (
            built_index["build_result"].manifest_sha256
        ),
    }
    parameters.update(overrides)
    return retrieval.load_sop_artifact(**parameters)


def _update_manifest_and_trust(built_index, **updates):
    manifest_path = built_index["manifest_path"]
    manifest = json.loads(manifest_path.read_bytes())
    manifest.update(updates)
    manifest_bytes = retrieval._canonical_json_bytes(manifest)
    manifest_path.write_bytes(manifest_bytes)
    return hashlib.sha256(manifest_bytes).hexdigest()


def _replace_artifact_vectors(built_index, mutate):
    artifact_path = built_index["artifact_path"]
    with np.load(artifact_path, allow_pickle=False) as archive:
        record_ids = archive["record_ids"]
        vectors = mutate(archive["vectors"].copy())
    output = io.BytesIO()
    np.savez(
        output,
        record_ids=record_ids,
        vectors=vectors,
    )
    artifact_bytes = output.getvalue()
    artifact_path.write_bytes(artifact_bytes)
    artifact_hash = hashlib.sha256(artifact_bytes).hexdigest()
    manifest_hash = _update_manifest_and_trust(
        built_index,
        vectors_sha256=artifact_hash,
    )
    return artifact_hash, manifest_hash


def test_builds_temporary_artifact_with_exactly_32_approved_records(
    built_index,
):
    index = _load(built_index)

    assert built_index["build_result"].approved_record_count == 32
    assert len(index.records) == 32
    assert all(record["approval_status"] == "Approved" for record in index.records)
    assert all("DRAFT" not in record["document_id"] for record in index.records)
    assert all("RETIRED" not in record["document_id"] for record in index.records)


def test_artifact_build_is_deterministic(built_index, tmp_path):
    repeated = retrieval.build_sop_artifact(
        built_index["source_path"],
        tmp_path / "repeated.npz",
        tmp_path / "repeated.json",
        model=FakeEmbeddingModel(),
    )

    assert repeated.artifact_sha256 == built_index["build_result"].artifact_sha256
    assert repeated.manifest_sha256 == built_index["build_result"].manifest_sha256


def test_retrieval_ranks_by_cosine_and_preserves_citation_metadata(built_index):
    results = retrieval.retrieve_sop_matches(
        "SOP section 3",
        built_index["source_data"],
        source_csv_path=built_index["source_path"],
        artifact_path=built_index["artifact_path"],
        manifest_path=built_index["manifest_path"],
        trusted_artifact_sha256=built_index["build_result"].artifact_sha256,
        trusted_manifest_sha256=built_index["build_result"].manifest_sha256,
        model=FakeEmbeddingModel(),
    )

    assert results[0]["metadata"] == {
        "document_id": "SOP_003",
        "title": "Operational SOP 3",
        "section": "S3",
        "version": "1.0",
        "owner": "Operations (synthetic)",
        "approval_status": "Approved",
        "exception_category": "Operations",
        "content_origin": "Synthetic",
    }
    assert results[0]["content"] == (
        "Title: Operational SOP 3\n"
        "Section: S3\n"
        "Content: SOP section 3 operational instruction."
    )
    assert results[0]["distance"] == pytest.approx(0.0)
    assert all(result["distance"] == pytest.approx(1.0) for result in results[1:])


def test_missing_artifact_fails_closed(built_index):
    built_index["artifact_path"].unlink()

    with pytest.raises(retrieval.SOPArtifactError, match="missing"):
        _load(built_index)


def test_missing_manifest_fails_closed(built_index):
    built_index["manifest_path"].unlink()

    with pytest.raises(retrieval.SOPArtifactError, match="missing"):
        _load(built_index)


@pytest.mark.parametrize("filename_key", ["artifact_path", "manifest_path"])
def test_untrusted_file_changes_fail_closed(built_index, filename_key):
    target = built_index[filename_key]
    target.write_bytes(target.read_bytes() + b"untrusted change")

    with pytest.raises(retrieval.SOPArtifactError, match="not trusted"):
        _load(built_index)


def test_corrupt_npz_fails_closed(built_index):
    built_index["artifact_path"].write_bytes(b"not an npz file")
    artifact_hash = hashlib.sha256(
        built_index["artifact_path"].read_bytes()
    ).hexdigest()
    manifest_hash = _update_manifest_and_trust(
        built_index,
        vectors_sha256=artifact_hash,
    )

    with pytest.raises(retrieval.SOPArtifactError, match="malformed"):
        _load(
            built_index,
            trusted_artifact_sha256=artifact_hash,
            trusted_manifest_sha256=manifest_hash,
        )


def test_corrupt_manifest_fails_closed(built_index):
    built_index["manifest_path"].write_bytes(b"{")
    manifest_hash = hashlib.sha256(b"{").hexdigest()

    with pytest.raises(retrieval.SOPArtifactError, match="malformed"):
        _load(
            built_index,
            trusted_manifest_sha256=manifest_hash,
        )


def test_source_csv_hash_mismatch_fails_closed(built_index):
    built_index["source_path"].write_text("changed source", encoding="utf-8")

    with pytest.raises(retrieval.SOPArtifactError, match="source CSV hash"):
        _load(built_index)


def test_changed_sop_text_fails_closed(built_index):
    changed = built_index["source_data"].copy(deep=True)
    changed.loc[0, "text"] = "Changed operational instruction."

    with pytest.raises(retrieval.SOPArtifactError, match="Approved SOP source rows"):
        _load(built_index, sop_data=changed)


def test_changed_approval_status_fails_closed(built_index):
    changed = built_index["source_data"].copy(deep=True)
    changed.loc[0, "approval_status"] = "Draft"

    with pytest.raises(retrieval.SOPArtifactError):
        _load(built_index, sop_data=changed)


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"document_id": "SOP_001", "section": "S1"}, "duplicated"),
        ({"document_id": ""}, "missing"),
    ],
)
def test_duplicate_or_missing_record_ids_fail_closed(
    built_index,
    updates,
    message,
):
    changed = built_index["source_data"].copy(deep=True)
    for field, value in updates.items():
        changed.loc[0, field] = value

    with pytest.raises(retrieval.SOPArtifactError, match=message):
        _load(built_index, sop_data=changed)


def test_wrong_model_revision_fails_closed(built_index):
    manifest_hash = _update_manifest_and_trust(
        built_index,
        model_revision="wrong-revision",
    )

    with pytest.raises(retrieval.SOPArtifactError, match="model_revision"):
        _load(built_index, trusted_manifest_sha256=manifest_hash)


def test_incorrect_vector_shape_fails_closed(built_index):
    artifact_hash, manifest_hash = _replace_artifact_vectors(
        built_index,
        lambda vectors: vectors[:, :-1],
    )

    with pytest.raises(retrieval.SOPArtifactError, match="dimensions"):
        _load(
            built_index,
            trusted_artifact_sha256=artifact_hash,
            trusted_manifest_sha256=manifest_hash,
        )


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_non_finite_vectors_fail_closed(built_index, invalid_value):
    def mutate(vectors):
        vectors[0, 0] = invalid_value
        return vectors

    artifact_hash, manifest_hash = _replace_artifact_vectors(
        built_index,
        mutate,
    )

    with pytest.raises(retrieval.SOPArtifactError, match="invalid values"):
        _load(
            built_index,
            trusted_artifact_sha256=artifact_hash,
            trusted_manifest_sha256=manifest_hash,
        )


def test_non_normalized_vectors_fail_closed(built_index):
    artifact_hash, manifest_hash = _replace_artifact_vectors(
        built_index,
        lambda vectors: vectors * 2.0,
    )

    with pytest.raises(retrieval.SOPArtifactError, match="not normalized"):
        _load(
            built_index,
            trusted_artifact_sha256=artifact_hash,
            trusted_manifest_sha256=manifest_hash,
        )


def test_missing_local_embedding_model_fails_closed(
    built_index,
    monkeypatch,
):
    monkeypatch.setattr(
        retrieval,
        "get_local_embedding_model",
        lambda: (_ for _ in ()).throw(
            retrieval.SOPArtifactError("model unavailable")
        ),
    )

    with pytest.raises(retrieval.SOPArtifactError, match="model unavailable"):
        retrieval.retrieve_sop_matches(
            "SOP section 3",
            built_index["source_data"],
            source_csv_path=built_index["source_path"],
            artifact_path=built_index["artifact_path"],
            manifest_path=built_index["manifest_path"],
            trusted_artifact_sha256=built_index["build_result"].artifact_sha256,
            trusted_manifest_sha256=built_index["build_result"].manifest_sha256,
        )


def test_model_loading_is_pinned_and_local_only(monkeypatch):
    captured = {}

    class LocalOnlyModel(FakeEmbeddingModel):
        def __init__(self, model_id, **kwargs):
            captured["model_id"] = model_id
            captured.update(kwargs)

    monkeypatch.setattr(retrieval, "SentenceTransformer", LocalOnlyModel)
    retrieval.get_local_embedding_model.cache_clear()
    try:
        retrieval.get_local_embedding_model()
    finally:
        retrieval.get_local_embedding_model.cache_clear()

    assert captured == {
        "model_id": retrieval.EMBEDDING_MODEL_ID,
        "revision": retrieval.EMBEDDING_MODEL_REVISION,
        "local_files_only": True,
        "device": "cpu",
    }


def test_retrieval_never_imports_or_calls_chroma(
    built_index,
    monkeypatch,
):
    def forbid_chroma_operation(operation_name):
        def fail(*args, **kwargs):
            pytest.fail(
                f"The independent retrieval path attempted Chroma "
                f"operation '{operation_name}'."
            )

        return fail

    for operation_name in (
        "PersistentClient",
        "EphemeralClient",
        "get_collection",
        "get_or_create_collection",
    ):
        monkeypatch.setattr(
            chromadb,
            operation_name,
            forbid_chroma_operation(operation_name),
            raising=False,
        )

    for operation_name in ("get_collection", "get_or_create_collection"):
        monkeypatch.setattr(
            Client,
            operation_name,
            forbid_chroma_operation(operation_name),
        )

    for operation_name in ("query", "get", "peek", "count"):
        monkeypatch.setattr(
            Collection,
            operation_name,
            forbid_chroma_operation(operation_name),
        )

    monkeypatch.setattr(
        rag_engine,
        "get_collection",
        forbid_chroma_operation("rag_engine.get_collection"),
    )
    monkeypatch.setattr(
        rag_engine,
        "search_sop_semantic_readonly",
        forbid_chroma_operation("rag_engine.search_sop_semantic_readonly"),
    )

    real_import = builtins.__import__

    def forbid_chroma_import(name, *args, **kwargs):
        if name == "chromadb" or name.startswith("chromadb."):
            pytest.fail("The independent retrieval path imported Chroma.")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", forbid_chroma_import)
    monkeypatch.setitem(sys.modules, "chromadb", None)

    results = retrieval.retrieve_sop_matches(
        "SOP section 3",
        built_index["source_data"],
        source_csv_path=built_index["source_path"],
        artifact_path=built_index["artifact_path"],
        manifest_path=built_index["manifest_path"],
        trusted_artifact_sha256=built_index["build_result"].artifact_sha256,
        trusted_manifest_sha256=built_index["build_result"].manifest_sha256,
        model=FakeEmbeddingModel(),
    )

    assert results[0]["metadata"]["document_id"] == "SOP_003"
