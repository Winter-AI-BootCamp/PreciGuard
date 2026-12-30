"""홍수와 대설 폴더의 파일을 ChromaDB에 따로 넣는다. 파일 하나 = 자료 하나.

설치: uv add sentence-transformers chromadb
실행: uv run python chroma_넣기.py
"""
from pathlib import Path
import json
import chromadb
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).resolve().parent
model = SentenceTransformer("jhgan/ko-sroberta-multitask")
rows = [json.loads(x) for x in (HERE / "RAG_목록.jsonl").read_text(encoding="utf-8").splitlines()]
db = chromadb.PersistentClient(path=str(HERE / "chroma_db"))


def embed(texts):
    return model.encode(texts, normalize_embeddings=True).tolist()


# 보관함 이름은 영어만 쓸 수 있다.
BOX = {"홍수": "flood", "대설": "snow"}
TEST = {"홍수": "지하차도에 물이 고이면 몇 cm에서 막아야 하나요?", "대설": "도로에 눈이 몇 cm 쌓이면 막을 수 있나요?"}

for name, box in BOX.items():
    part = [r for r in rows if r["재난"] == name]
    col = db.get_or_create_collection(box, metadata={"hnsw:space": "cosine"})
    # ko-sroberta는 128토큰까지만 읽으므로 검색문(제목과 상황 설명 첫 줄)으로 찾고,
    # 답을 쓸 때는 파일 전체(documents)를 쓴다.
    col.upsert(
        ids=[r["id"] for r in part],
        embeddings=embed([r["검색문"] for r in part]),
        documents=[(HERE / r["파일"]).read_text(encoding="utf-8") for r in part],
        metadatas=[{k: r[k] for k in ("파일", "재난", "구분", "제목", "출처")} for r in part],
    )
    print(name, "넣은 파일 수:", col.count())
    res = col.query(query_embeddings=embed([TEST[name]]), n_results=3)
    for m in res["metadatas"][0]:
        print("  -", m["제목"])
