import os
import json
import numpy as np
from sklearn.preprocessing import normalize
from gensim.parsing.preprocessing import remove_stopwords
from gensim.models import KeyedVectors

w2v_model = KeyedVectors.load("../../code/encoding/w2v-model/glove-wiki-gigaword-100.model")
input_dirs = ['../../data/chunks/posts', '../../data/chunks/meds']
output_dir = '../../data/encoded-chunks/w2v'
chunk_vectors = []
chunk_metadata = []


def text_to_vector(t):
    words = remove_stopwords(t.lower()).split()
    vectors = [w2v_model[word] for word in words if word in w2v_model]
    return np.mean(vectors, axis=0) if vectors else np.zeros(w2v_model.vector_size)


for input_dir in input_dirs:
    for filename in sorted(os.listdir(input_dir)):
        if filename.endswith('.txt'):
            path = os.path.join(input_dir, filename)
            with open(path, 'r', encoding='utf-8') as f:
                text = f.read().strip()
                vec = text_to_vector(text)
                chunk_vectors.append(vec)
                chunk_metadata.append({
                    'chunk_id': len(chunk_metadata),
                    'filename': filename,
                    'source_dir': os.path.basename(input_dir),
                    'text': text
                })

chunk_vectors = normalize(np.array(chunk_vectors))
np.save(os.path.join(output_dir, 'w2v_matrix.npy'), chunk_vectors)

with open(os.path.join(output_dir, 'w2v_metadata.json'), 'w', encoding='utf-8') as f:
    json.dump(chunk_metadata, f, indent=2, ensure_ascii=False)

print(f"Word2Vec encoding completed with GloVe. Total chunks: {len(chunk_vectors)}.")
