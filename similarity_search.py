import numpy as np


def find_top_k_similar(query_emb, doc_embeddings, k=3):
    # Convert to arrays
    docs = np.array(doc_embeddings) 
    q = np.array(query_emb)         

    # steps to normalize the vectors
    #  1. np.linalg.norm(docs, axis=1, keepdims=True) claculates the norm of each doc embedding
    #     which is nothing but the magnitude of the vector.We add a small value (1e-10) to prevent division by zero in case of zero-length vectors.
    #  2. Divide each doc embedding by its norm to get the normalized vector. This ensures that all vectors have a length of 1, which is essential for cosine similarity.
    doc_norm = docs / (np.linalg.norm(docs, axis=1, keepdims=True) + 1e-10)
    
    # We need to flatten the query embed because the shape of query embed is (1, 384) and the shape of doc embed is (N, 384).
    # so dot product will not work hence we convert query embed to (384,) by flattening it.
    q_flat = q.flatten()
    # now we normalize the query vector in the same way as the doc vectors to ensure that we are comparing unit vectors when calculating cosine similarity.
    q_norm = q_flat / (np.linalg.norm(q_flat) + 1e-10)

    # 3. Compute Similarity (Result is 1D array of 4 scores)
    sims = np.dot(doc_norm, q_norm) 

    # 4. Sort and Slice
    topk_idx = np.argsort(-sims)[:k]
    
    return topk_idx.tolist(), sims[topk_idx].tolist()


def get_top_k_similar_chunks(query_emb, doc_embeddings, chunks, k=3):
    indices, scores = find_top_k_similar(query_emb, doc_embeddings, k)
    similar_chunks = [chunks[i] for i in indices]
    # Combine your retrieved chunks into one string

    context_text = "\n\n".join([f"Source {i+1}: {text}" for i, text in enumerate(similar_chunks)])

    return context_text

# print(get_top_k_similar_chunks([0.1, 0.2, 0.3], [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]], ["Chunk 1", "Chunk 2", "Chunk 3"], k=2))