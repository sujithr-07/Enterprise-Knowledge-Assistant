
def chunk_records(records, chunk_size=500, overlap=50):
    """
    Split records into word-based chunks.

    chunk_size: maximum approximate words per chunk.
    overlap: words repeated between adjacent chunks.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be >= 0 and smaller than chunk_size"
        )

    all_chunks = []

    for record in records:

        words = record["text"].split()

        if not words:
            continue

        start = 0
        chunk_number = 0

        while start < len(words):

            end = min(start + chunk_size, len(words))

            chunk_text = " ".join(words[start:end])

            metadata = {
                key: value
                for key, value in record.items()
                if key != "text"
            }

            all_chunks.append({
                "text": chunk_text,
                "metadata": metadata,
                "chunk_index": chunk_number
            })

            chunk_number += 1

            if end == len(words):
                break

            start += chunk_size - overlap

    return all_chunks
