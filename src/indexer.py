
import hashlib
import json
from pathlib import Path


class IndexManager:

    def __init__(self, index_directory):

        self.index_directory = Path(index_directory)

        self.index_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        self.chunks_file = (
            self.index_directory / "chunks.jsonl"
        )

        self.manifest_file = (
            self.index_directory / "manifest.json"
        )

    @staticmethod
    def calculate_hash(content):

        return hashlib.sha256(content).hexdigest()

    @staticmethod
    def stable_id(value):

        return hashlib.sha256(
            value.encode("utf-8")
        ).hexdigest()

    def load_manifest(self):

        if not self.manifest_file.exists():
            return {"files": {}}

        with open(
            self.manifest_file,
            "r",
            encoding="utf-8"
        ) as file:
            return json.load(file)

    def load_chunks(self):

        if not self.chunks_file.exists():
            return {}

        chunks = {}

        with open(
            self.chunks_file,
            "r",
            encoding="utf-8"
        ) as file:

            for line in file:

                if line.strip():

                    chunk = json.loads(line)

                    chunks[chunk["chunk_id"]] = chunk

        return chunks

    def save(self, chunks, manifest):

        temp_chunks = self.chunks_file.with_suffix(".tmp")
        temp_manifest = self.manifest_file.with_suffix(".tmp")

        with open(
            temp_chunks,
            "w",
            encoding="utf-8"
        ) as file:

            for chunk in sorted(
                chunks.values(),
                key=lambda item: item["chunk_id"]
            ):
                file.write(
                    json.dumps(
                        chunk,
                        ensure_ascii=False
                    ) + "\n"
                )

        with open(
            temp_manifest,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                manifest,
                file,
                indent=2,
                ensure_ascii=False
            )

        temp_chunks.replace(self.chunks_file)
        temp_manifest.replace(self.manifest_file)

    def make_chunk_id(
        self,
        relative_path,
        file_hash,
        chunk_index,
        text
    ):

        identity = (
            f"{relative_path}|"
            f"{file_hash}|"
            f"{chunk_index}|"
            f"{text}"
        )

        return self.stable_id(identity)
