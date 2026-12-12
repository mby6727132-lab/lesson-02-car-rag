from rag.chunking import Chunk
from rag.answer import Answer, Citation, verify_citations

chunks = [Chunk(id="doc#0", doc_id="doc", text="לעצור בצד\nבבטחה ולהזמין גרר", meta={})]

answer = Answer(
    answer="test",
    citations=[
        Citation(chunk_id="doc#0", quote="לעצור בצד   בבטחה"),
        Citation(chunk_id="doc#0", quote="אחריות ל-7 שנים"),
        Citation(chunk_id="other#1", quote="לעצור בצד"),
    ],
    insufficient_context=False,
)

bad = verify_citations(answer, chunks)
print(len(bad))
print([c.chunk_id for c in bad])