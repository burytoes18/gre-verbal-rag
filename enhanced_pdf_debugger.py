
import fitz  # PyMuPDF
import re
import json
import argparse
from pathlib import Path

def extract_semantic_chunks(pdf_path: str):
    doc = fitz.open(pdf_path)
    chunks = []
    current_chunk = {
        "title": None,
        "text": ""
    }

    # Use leftmost indentation and bold font as signal for a new chunk
    def is_new_framework(line: str):
        return bool(re.match(r'^(Framework|Math Strategy|Time Contrast|Block of|Explanation|Example)', line.strip(), re.IGNORECASE))

    for page in doc:
        blocks = page.get_text("blocks")
        for b in blocks:
            text = b[4].strip()
            if not text:
                continue
            lines = text.split("\n")
            for line in lines:
                clean = line.strip()
                if is_new_framework(clean):
                    if current_chunk["title"] and current_chunk["text"].strip():
                        chunks.append(current_chunk)
                    current_chunk = {
                        "title": clean,
                        "text": ""
                    }
                else:
                    current_chunk["text"] += clean + " "

    # Add final chunk
    if current_chunk["title"] and current_chunk["text"].strip():
        chunks.append(current_chunk)

    return chunks

def save_chunks(chunks, output_path):
    with open(output_path, "w") as f:
        json.dump(chunks, f, indent=2)
    print(f"✅ Saved {len(chunks)} chunks to {output_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf_path", help="Path to PDF to chunk")
    parser.add_argument("--output", required=True, help="Path to save output JSON")
    args = parser.parse_args()

    chunks = extract_semantic_chunks(args.pdf_path)
    save_chunks(chunks, args.output)

if __name__ == "__main__":
    main()
