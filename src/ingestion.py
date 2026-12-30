
import hashlib
import json
import time
from pathlib import Path

from src.document_loader import (
    discover_documents,
    load_document,
    detect_domain
)

from src.chunker import chunk_records
from src.indexer import IndexManager


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
INDEX_DIR = BASE_DIR / "index"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def calculate_file_hash(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for block in iter(
            lambda: file.read(65536),
            b""
        ):
            sha256.update(block)

    return sha256.hexdigest()


def get_category(file_path):

    name = file_path.stem.lower()

    if file_path.parent.name.lower() == "csv":
        return name

    if any(word in name for word in ["bitcoin", "ethereum", "blockchain"]):
        return "blockchain"

    if any(word in name for word in ["wormhole", "time", "timelike", "physics"]):
        return "time_travel_physics"

    return "artificial_intelligence"


def run_ingestion():

    start_time = time.perf_counter()

    manager = IndexManager(INDEX_DIR)

    manifest = manager.load_manifest()
    existing_chunks = manager.load_chunks()

    old_files = manifest.get("files", {})

    new_files = {}

    discovered_files = discover_documents(DATA_DIR)

    processed_files = 0
    skipped_files = 0
    failed_files = 0

    added_chunks = 0
    unchanged_chunks = 0

    skipped_names = []
    failed_names = []

    for file_path in discovered_files:

        relative_path = file_path.relative_to(
            DATA_DIR
        ).as_posix()

        try:

            file_hash = calculate_file_hash(file_path)

            previous = old_files.get(relative_path)

            # Skip unchanged documents.
            if (
                previous
                and previous.get("file_hash") == file_hash
                and all(
                    chunk_id in existing_chunks
                    for chunk_id in previous.get("chunk_ids", [])
                )
            ):

                new_files[relative_path] = previous

                skipped_files += 1

                unchanged_chunks += len(
                    previous.get("chunk_ids", [])
                )

                skipped_names.append(relative_path)

                continue

            # Extract document content.
            records = load_document(file_path)

            # Convert extracted records into chunks.
            chunks = chunk_records(
                records,
                chunk_size=CHUNK_SIZE,
                overlap=CHUNK_OVERLAP
            )

            # Remove old chunks belonging to this modified file.
            if previous:

                for old_id in previous.get("chunk_ids", []):

                    existing_chunks.pop(
                        old_id,
                        None
                    )

            current_chunk_ids = []

            for chunk in chunks:

                chunk_id = manager.make_chunk_id(
                    relative_path,
                    file_hash,
                    chunk["chunk_index"],
                    chunk["text"]
                )

                metadata = {
                    "source": relative_path,
                    "filename": file_path.name,
                    "file_type": file_path.suffix.lower().replace(".", ""),
                    "domain": detect_domain(file_path),
                    "category": get_category(file_path),
                    "file_hash": file_hash,
                    **chunk["metadata"],
                    "chunk_index": chunk["chunk_index"]
                }

                document = {
                    "chunk_id": chunk_id,
                    "text": chunk["text"],
                    "metadata": metadata
                }

                existing_chunks[chunk_id] = document

                current_chunk_ids.append(chunk_id)

            new_files[relative_path] = {
                "file_hash": file_hash,
                "chunk_count": len(current_chunk_ids),
                "chunk_ids": current_chunk_ids
            }

            processed_files += 1
            added_chunks += len(current_chunk_ids)

        except Exception as error:

            failed_files += 1
            failed_names.append(relative_path)

            # Preserve the previous indexed version on failure.
            if relative_path in old_files:
                new_files[relative_path] = old_files[relative_path]

            print(
                f"[ERROR] {relative_path}: {error}"
            )

    # Preserve old manifest entries if a file failed.
    # Remove entries for successfully absent/deleted files.
    new_manifest = {
        "files": new_files
    }

    manager.save(
        existing_chunks,
        new_manifest
    )

    elapsed = time.perf_counter() - start_time

    total_chunks = len(existing_chunks)

    print("\n" + "=" * 55)
    print("          INGESTION SUMMARY")
    print("=" * 55)

    print(f"Files discovered       : {len(discovered_files)}")
    print(f"Files processed        : {processed_files}")
    print(f"Unchanged files skipped: {skipped_files}")
    print(f"Failed files           : {failed_files}")
    print(f"Chunks added           : {added_chunks}")
    print(f"Unchanged chunks       : {unchanged_chunks}")
    print(f"Total indexed chunks   : {total_chunks}")
    print(f"Execution time         : {elapsed:.3f} seconds")

    print("\nSkipped files:")

    if skipped_names:
        for name in skipped_names:
            print(f"  - {name}")
    else:
        print("  None")

    if failed_names:
        print("\nFailed files:")
        for name in failed_names:
            print(f"  - {name}")

    print("=" * 55)

    if failed_files:
        raise RuntimeError(
            f"Ingestion completed with {failed_files} failed files."
        )


if __name__ == "__main__":
    run_ingestion()
