import os
import numpy as np
from scipy.sparse import load_npz
import json
from tqdm import tqdm

bm25_dir = '../../data/encoded-chunks/bm25'
w2v_dir = '../../data/encoded-chunks/w2v'
output_dir = '../../data/encoded-chunks/combined'
os.makedirs(output_dir, exist_ok=True)

bm25_sparse = load_npz(os.path.join(bm25_dir, 'bm25_matrix.npz'))
w2v_matrix = np.load(os.path.join(w2v_dir, 'w2v_matrix.npy'))

assert bm25_sparse.shape[0] == w2v_matrix.shape[0], "Mismatch in number of chunks"

n_chunks = bm25_sparse.shape[0]
bm25_dim = bm25_sparse.shape[1]
w2v_dim = w2v_matrix.shape[1]
combined_dim = bm25_dim + w2v_dim

combined_matrix = np.memmap(
    os.path.join(output_dir, 'combined_matrix.dat'),
    dtype='float32',
    mode='w+',
    shape=(n_chunks, combined_dim)
)

for i in tqdm(range(n_chunks), desc="Combining vectors"):
    bm25_row = bm25_sparse.getrow(i)
    w2v_vec = w2v_matrix[i]
    combined_row = np.zeros(combined_dim, dtype='float32')
    if bm25_row.nnz > 0:
        combined_row[:bm25_dim][bm25_row.indices] = bm25_row.data
    combined_row[bm25_dim:] = w2v_vec
    combined_matrix[i] = combined_row

combined_matrix.flush()

with open(os.path.join(bm25_dir, 'bm25_metadata.json'), encoding='utf-8') as f:
    metadata = json.load(f)
with open(os.path.join(output_dir, 'combined_metadata.json'), 'w', encoding='utf-8') as f:
    json.dump(metadata, f, indent=2, ensure_ascii=False)

print(f"Combined encoding (BM25 + W2V) completed. Shape: {combined_matrix.shape}. Saved to: {output_dir}")
