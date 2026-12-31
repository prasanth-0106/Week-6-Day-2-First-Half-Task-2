-- Reference SQL used by pgvector_demo.py (%s are bound parameters).

-- 3 nearest rows by cosine distance
SELECT id, category, content, embedding <=> %s AS distance
FROM documents
ORDER BY embedding <=> %s
LIMIT 3;

-- HNSW index for cosine distance
CREATE INDEX documents_embedding_hnsw
ON documents USING hnsw (embedding vector_cosine_ops);

-- Filtered search
SELECT id, category, content, embedding <=> %s AS distance
FROM documents
WHERE category = %s
ORDER BY embedding <=> %s
LIMIT 3;

-- Bonus: L2 distance and inner product (<#> returns the NEGATIVE inner product)
SELECT id, content, embedding <-> %s AS distance
FROM documents ORDER BY embedding <-> %s LIMIT 3;

SELECT id, content, embedding <#> %s AS distance
FROM documents ORDER BY embedding <#> %s LIMIT 3;
