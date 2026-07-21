import retriever

query = "news about israel gaza war"
top_k = 5

print("\n🔍 BM25 Results:")
results_bm25 = retriever.search_bm25(query, top_k)
for i, res in enumerate(results_bm25, 1):
    print(f"\n#{i} | Score: {res['score']:.4f} | File: {res['filename']}")
    print(res['text'])

print("\n🔍 Word2Vec Results:")
results_w2v = retriever.search_w2v(query, top_k)
for i, res in enumerate(results_w2v, 1):
    print(f"\n#{i} | Score: {res['score']:.4f} | File: {res['filename']}")
    print(res['text'])

print("\n🔍 Combined Results:")
results_combined = retriever.search_combined(query, top_k)
for i, res in enumerate(results_combined, 1):
    print(f"\n#{i} | Score: {res['score']:.4f} | File: {res['filename']}")
    print(res['text'])

"""
results = [{'chunk_id': int, 'filename': string, 'source_dir': string, 'text': string, 'score': float}, {}....]
"""
