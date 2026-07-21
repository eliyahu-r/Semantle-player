from gensim.models import KeyedVectors
from sklearn.metrics.pairwise import cosine_similarity
from gensim.parsing.preprocessing import remove_stopwords
from sklearn.preprocessing import normalize
from scipy.sparse import load_npz
import joblib
import json
import numpy as np
import heapq

print("Loading models and data...")

MIN_LEN = 7

bm25_dir = "../../data/encoded-chunks/bm25"
w2v_dir = "../../data/encoded-chunks/w2v"
model_dir = "../../code/encoding/w2v-model/glove-wiki-gigaword-100.model"
combined_dir = "../../data/encoded-chunks/combined"

bm25_vectorizer = joblib.load(bm25_dir + "/bm25_vectorizer.pkl")
bm25_matrix = normalize(load_npz(bm25_dir + "/bm25_matrix.npz"), axis=1)
with open(bm25_dir + "/bm25_metadata.json", encoding='utf-8') as f1:
    bm25_metadata = json.load(f1)

w2v_model = KeyedVectors.load(model_dir)
w2v_matrix = normalize(np.load(w2v_dir + "/w2v_matrix.npy"), axis=1)
with open(w2v_dir + "/w2v_metadata.json", encoding='utf-8') as f2:
    w2v_metadata = json.load(f2)

num_chunks = 6378
vector_size = 96408
dtype = np.float64
with open(combined_dir + "/combined_metadata.json", encoding='utf-8') as f3:
    combined_metadata = json.load(f3)

print("All models loaded successfully.\n")


def search_bm25(query, top_k):
    query_vec = bm25_vectorizer.transform([query])
    scores = cosine_similarity(bm25_matrix, query_vec).ravel()
    top_indices = np.argsort(scores)[::-1]
    filtered = [i for i in top_indices if len(bm25_metadata[i]["text"].split()) > MIN_LEN][:top_k]
    return [bm25_metadata[i] | {"score": float(scores[i])} for i in filtered]


def search_w2v(query, top_k):
    words = remove_stopwords(query.lower()).split()
    vectors = [w2v_model[w] for w in words if w in w2v_model]
    query_vec = np.mean(vectors, axis=0).reshape(1, -1) if vectors else np.zeros((1, w2v_matrix.shape[1]))
    scores = cosine_similarity(w2v_matrix, query_vec).ravel()
    top_indices = np.argsort(scores)[::-1]
    filtered = [i for i in top_indices if len(w2v_metadata[i]["text"].split()) > MIN_LEN][:top_k]
    return [w2v_metadata[i] | {"score": float(scores[i])} for i in filtered]


def search_combined(query, top_k):
    query_bm25 = bm25_vectorizer.transform([query]).toarray()
    words = remove_stopwords(query.lower()).split()
    vectors = [w2v_model[w] for w in words if w in w2v_model]
    query_w2v = np.mean(vectors, axis=0).reshape(1, -1) if vectors else np.zeros((1, w2v_model.vector_size))
    query_vec = np.concatenate([query_bm25, query_w2v], axis=1)

    top_results = []
    with open(combined_dir + "/combined_matrix.dat", "rb") as f:
        for i in range(num_chunks):
            vec_bytes = f.read(vector_size * 8)
            if not vec_bytes:
                break
            vec = np.frombuffer(vec_bytes, dtype=dtype)
            score = cosine_similarity(query_vec, vec.reshape(1, -1))[0][0]

            if len(top_results) < top_k:
                heapq.heappush(top_results, (score, i))
            else:
                heapq.heappushpop(top_results, (score, i))

    top_results = sorted(top_results, reverse=True)
    filtered = [(score, i) for score, i in top_results if len(combined_metadata[i]["text"].split()) > MIN_LEN][:top_k]
    return [combined_metadata[i] | {"score": float(score)} for score, i in filtered]
