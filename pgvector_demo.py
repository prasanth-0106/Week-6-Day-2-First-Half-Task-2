"""Task 2: semantic search with PostgreSQL + pgvector."""
import os
import re
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

DB_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5433/vectordb")
HERE = Path(__file__).parent

SENTENCES = {
    "technology": [
        "Python is a popular programming language.",
        "PostgreSQL is a powerful relational database.",
        "Machine learning models learn patterns from data.",
        "Docker packages applications into containers.",
        "Vector databases store embeddings for similarity search.",
    ],
    "sports": [
        "Cricket is the most followed sport in India.",
        "The striker scored a goal in the final minute.",
        "A marathon covers a little over 42 kilometres.",
        "Tennis players compete at Wimbledon every summer.",
        "The team won the championship after a tough match.",
    ],
    "food": [
        "Idli and sambar make a classic South Indian breakfast.",
        "Pizza is baked in a very hot oven.",
        "Fresh fruit is a healthy snack.",
        "Biryani is cooked with fragrant rice and spices.",
        "Filter coffee is brewed with roasted beans and chicory.",
    ],
    "travel": [
        "The Taj Mahal attracts visitors from all over the world.",
        "Ooty is a cool hill station in Tamil Nadu.",
        "Book train tickets early during the festival season.",
        "A passport is required for international flights.",
        "Marina Beach is a long sandy beach in Chennai.",
    ],
}

QUERY = "How can I search for similar text in a database?"
CATEGORY = "technology"

SEARCH = """SELECT id, category, content, embedding {op} %s AS distance
FROM documents {where}
ORDER BY embedding {op} %s
LIMIT 3"""


def search(cur, vec, op="<=>", category=None, explain=False):
    where = "WHERE category = %s" if category else ""
    sql = SEARCH.format(op=op, where=where)  # op/where are fixed strings, not user input
    if explain:
        sql = "EXPLAIN ANALYZE " + sql
    params = [vec, category, vec] if category else [vec, vec]
    cur.execute(sql, params)
    return cur.fetchall()


def show(title, rows):
    print(f"\n=== {title} ===")
    for row in rows:
        if len(row) == 1:  # EXPLAIN output line
            print(re.sub(r"'\[.*?\]'", "'[query vector]'", row[0]))  # keep plans readable
        else:
            print(f"{row[0]:>3} [{row[1]}] {row[3]: .4f}  {row[2]}")


def main():
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")  # 384 dimensions
    rows = [(text, cat) for cat, texts in SENTENCES.items() for text in texts]
    vectors = model.encode([t for t, _ in rows], normalize_embeddings=True)
    query = model.encode(QUERY, normalize_embeddings=True)

    with psycopg.connect(DB_URL, autocommit=True) as conn:
        conn.execute((HERE / "schema.sql").read_text())
        register_vector(conn)
        # ClientCursor binds on the client, so EXPLAIN also accepts %s parameters
        with psycopg.ClientCursor(conn) as cur:
            cur.executemany(
                "INSERT INTO documents (content, category, embedding) VALUES (%s, %s, %s)",
                [(t, c, v) for (t, c), v in zip(rows, vectors)],
            )
            cur.execute("ANALYZE documents")
            print(f"Inserted {len(rows)} rows. Query: {QUERY!r}")

            show("Top 3 (cosine)", search(cur, query))
            show("EXPLAIN ANALYZE before index", search(cur, query, explain=True))

            cur.execute("CREATE INDEX documents_embedding_hnsw "
                        "ON documents USING hnsw (embedding vector_cosine_ops)")
            cur.execute("ANALYZE documents")
            show("EXPLAIN ANALYZE after index (planner's own choice)",
                 search(cur, query, explain=True))

            # With only 20 rows a sequential scan is cheaper, so force the index for the demo
            cur.execute("SET enable_seqscan = off")
            show("EXPLAIN ANALYZE after index (seqscan disabled)",
                 search(cur, query, explain=True))

            show(f"Filtered: category = {CATEGORY}", search(cur, query, category=CATEGORY))
            show("EXPLAIN ANALYZE filtered", search(cur, query, category=CATEGORY, explain=True))

            cur.execute("RESET enable_seqscan")
            for name, op in [("cosine <=>", "<=>"), ("L2 <->", "<->"),
                             ("negative inner product <#>", "<#>")]:
                show(f"Bonus: {name}", search(cur, query, op=op))


if __name__ == "__main__":
    main()
