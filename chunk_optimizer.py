
### 3) `chunk_optimizer.py` (EN)
```python
#!/usr/bin/env python3
"""
Adaptive chunking utility for RAG pipelines.
- Splits text by paragraphs/sentences with target token size and overlap.
- Prints stats (num_chunks, avg_len, compression ratio).
"""
import re, argparse, math, sys
from pathlib import Path

def simple_tokens(s: str) -> list[str]:
    return re.findall(r"\w+|\S", s)

def split_sentences(s: str) -> list[str]:
    # Lightweight splitter; keeps punctuation boundaries.
    return re.split(r"(?<=[.!?])\s+(?=[A-ZƏÖĞÇŞİIÜ0-9])", s.strip())

def chunk_text(text: str, target_tokens=380, overlap=50):
    sents = split_sentences(text)
    chunks, buf, size = [], [], 0
    for sent in sents:
        t = len(simple_tokens(sent))
        if size + t <= target_tokens or not buf:
            buf.append(sent); size += t
        else:
            chunks.append(" ".join(buf).strip())
            # overlap by tokens from tail
            tail = " ".join(simple_tokens(" ".join(buf))[-overlap:])
            buf = [tail, sent]; size = len(simple_tokens(tail)) + t
    if buf: chunks.append(" ".join(buf).strip())
    return chunks

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=str, required=True)
    ap.add_argument("--target", type=int, default=380)
    ap.add_argument("--overlap", type=int, default=50)
    args = ap.parse_args()

    text = Path(args.file).read_text(encoding="utf-8", errors="ignore")
    chunks = chunk_text(text, args.target, args.overlap)
    toks = len(simple_tokens(text))
    avg = sum(len(simple_tokens(c)) for c in chunks)/len(chunks)
    print(f"Chunks: {len(chunks)} | Avg tokens/chunk: {avg:.1f} | Total tokens: {toks} | Compression: {toks/max(1,len(chunks)):.1f}/chunk")
    # Write out for quick inspection
    out = Path(args.file).with_suffix(".chunks.txt")
    out.write_text("\n\n---\n\n".join(chunks), encoding="utf-8")
    print(f"Saved: {out}")

if __name__ == "__main__":
    main()
