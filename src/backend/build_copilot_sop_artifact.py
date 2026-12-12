from src.backend.app.copilot_sop_retrieval import (
    ARTIFACT_PATH,
    MANIFEST_PATH,
    SOURCE_CSV_PATH,
    build_sop_artifact,
)


def main() -> None:
    result = build_sop_artifact(
        source_csv_path=SOURCE_CSV_PATH,
        artifact_path=ARTIFACT_PATH,
        manifest_path=MANIFEST_PATH,
    )
    print(f"Approved SOP sections: {result.approved_record_count}")
    print(f"Source SHA-256: {result.source_sha256}")
    print(f"Approved rows SHA-256: {result.approved_rows_sha256}")
    print(f"Artifact SHA-256: {result.artifact_sha256}")
    print(f"Manifest SHA-256: {result.manifest_sha256}")
    print(
        "Update the release-trusted artifact and manifest SHA-256 constants "
        "in copilot_sop_retrieval.py after reviewing this build."
    )


if __name__ == "__main__":
    main()
