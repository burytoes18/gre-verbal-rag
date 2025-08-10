import json
import numpy as np
from sentence_transformers import SentenceTransformer
from pathlib import Path

def vectorize_chunks_and_save(json_dir: str, output_dir: str, model_name="sentence-transformers/all-MiniLM-L6-v2", verbose=True):
    # Load all JSON chunks in the directory
    json_files = list(Path(json_dir).glob("*.json"))
    all_chunks = []

    for jf in json_files:
        with open(jf, "r", encoding="utf-8") as f:
            chunks = json.load(f)
            all_chunks.extend(chunks)
        if verbose:
            print(f"Loaded {len(chunks)} chunks from {jf.name}")

    # Generate embeddings
    model = SentenceTransformer(model_name)

    texts = [chunk["text"] for chunk in all_chunks]
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)

    # Save embeddings and metadata
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(output_dir_path / "embeddings.npz", embeddings=embeddings)
    if verbose:
        print(f"Saved embeddings to {output_dir_path / 'embeddings.npz'}")

    # Metadata without text to keep it lightweight
    metadata = []
    for i, chunk in enumerate(all_chunks):
        meta = {
            "title": chunk.get("title", ""),
            "structure": chunk.get("structure", ""),
            "summary": chunk.get("summary", ""),
            "examples": chunk.get("examples", []),
            "source": "UserDoc",  # or you can add file info if needed
            "quality": 1.0  # optional, set or calculate if you add quality metrics
        }
        metadata.append(meta)

    with open(output_dir_path / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({"chunks": metadata, "total_chunks": len(metadata)}, f, indent=2, ensure_ascii=False)
    if verbose:
        print(f"Saved metadata to {output_dir_path / 'metadata.json'}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Vectorize new TC chunks for GRE app")
    parser.add_argument("--json_dir", type=str, help="Directory containing updated JSON chunks", required=True)
    parser.add_argument("--output_dir", type=str, help="Directory to save embeddings and metadata", required=True)
    parser.add_argument("--model", type=str, default="sentence-transformers/all-MiniLM-L6-v2", help="Embedding model")
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")
    args = parser.parse_args()

    vectorize_chunks_and_save(args.json_dir, args.output_dir, args.model, args.verbose)
