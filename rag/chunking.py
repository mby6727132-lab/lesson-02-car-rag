"""Splits documents into chunks. Each chunk keeps its own text and a copy of the document's metadata."""
from dataclasses import dataclass

from rag.loader import Doc


@dataclass
class Chunk:
    id: str            # "<doc id>#<number>", e.g. "of-210-city#2"
    doc_id: str
    text: str          # the original text, exactly as it will be shown to the model
    meta: dict


def chunk_fixed(doc: Doc, size: int = 350, overlap: int = 50) -> list[Chunk]:
    """Baseline: cut every `size` characters, with `overlap` characters repeated between neighbours."""
    chunks = []
    step = size - overlap
    for start in range(0, max(len(doc.text), 1), step):
        piece = doc.text[start:start + size]
        if piece.strip():
            chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, piece, dict(doc.meta)))
        if start + size >= len(doc.text):
            break
    return chunks


def chunk_by_headings(doc: Doc) -> list[Chunk]:
    lines = doc.text.split("\n")

    title = doc.id
    for line in lines:
        if line.startswith("# "):
            title = line[2:].strip()
            break

    chunks = []
    heading = None
    current = []

    def save():
        body = "\n".join(current).strip()
        if not body:
            return
        path = f"{title} › {heading}" if heading else title
        meta = dict(doc.meta)
        meta["section"] = heading if heading else ""
        chunks.append(Chunk(id=f"{doc.id}#{len(chunks)}", doc_id=doc.id, text=f"{path}\n{body}", meta=meta))

    for line in lines:
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            save()
            heading = line[3:].strip()
            current = []
        else:
            current.append(line)

    save()
    return chunks