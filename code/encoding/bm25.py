import os
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz
import joblib


input_dirs = ['../../data/chunks/posts', '../../data/chunks/meds']
output_dir = '../../data/encoded-chunks/bm25'

chunk_texts = []
chunk_metadata = []

for input_dir in input_dirs:
    for filename in sorted(os.listdir(input_dir)):
        if filename.endswith('.txt'):
            path = os.path.join(input_dir, filename)
            with open(path, 'r', encoding='utf-8') as f:
                text = f.read().strip()
                chunk_texts.append(text)
                chunk_metadata.append({
                    'chunk_id': len(chunk_metadata),
                    'filename': filename,
                    'source_dir': os.path.basename(input_dir),
                    'text': text
                })

vectorizer = TfidfVectorizer(norm=None, use_idf=True, smooth_idf=True)
bm25_matrix = vectorizer.fit_transform(chunk_texts)
save_npz(os.path.join(output_dir, 'bm25_matrix.npz'), bm25_matrix)
joblib.dump(vectorizer, os.path.join(output_dir, 'bm25_vectorizer.pkl'))

with open(os.path.join(output_dir, 'bm25_metadata.json'), 'w', encoding='utf-8') as f:
    json.dump(chunk_metadata, f, indent=2, ensure_ascii=False)

print(f"Combined BM25 encoding completed. Total chunks: {len(chunk_texts)}. Saved to: {output_dir}")
