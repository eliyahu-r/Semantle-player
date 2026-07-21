import pandas as pd
import os

df = pd.read_excel("../../data/raw-data/posts/posts_first_targil.xlsx", sheet_name=None)

print(list(df.keys()))  # ['A-J', 'BBC', 'J-P', 'NY-T']

df['A-J']['Body Text'] = df['A-J']['Body Text'].fillna(df['A-J']['title'])
aj_texts = df['A-J']['Body Text'].dropna().tolist()
total_aj = sum([len(doc.split()) for doc in aj_texts])
print("\nAvg. len of AJ (in words): ", int(total_aj/len(aj_texts)))

bbc_texts = df['BBC']['Body Text'].dropna().tolist()
total_bbc = sum([len(doc.split()) for doc in bbc_texts])
print("Avg. len of BBC (in words): ", int(total_bbc/len(bbc_texts)))

df['J-P']['Body'] = df['J-P']['Body'].fillna(df['J-P']['title'])
jp_texts = df['J-P']['Body'].dropna().tolist()
total_jp = sum([len(doc.split()) for doc in jp_texts])
print("Avg. len of JP (in words): ", int(total_jp/len(jp_texts)))

df['NY-T']['Body Text'] = df['NY-T']['Body Text'].fillna(df['NY-T']['title'])
nyt_texts = df['NY-T']['Body Text'].dropna().tolist()
total_nyt = sum([len(doc.split()) for doc in nyt_texts])
print("Avg. len of NYT (in words): ", int(total_nyt/len(nyt_texts)), "\n")

all_texts = {'AJ': aj_texts, 'BBC': bbc_texts, 'JP': jp_texts, 'NYT': nyt_texts}
output_dir = "../../data/text-data/posts"

for source, texts in all_texts.items():
    for i, text in enumerate(texts, 1):
        filename = f"{source}_{i}.txt"
        file_path = os.path.join(output_dir, filename)
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(text.strip())
    print(f"Saved {len(texts)} files for {source} to {output_dir}")
