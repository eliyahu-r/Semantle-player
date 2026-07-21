import pandas as pd
import os
import urllib.request

compressed_file = '../../data/raw-data/info-file-pdfs.csv'
output_dir = '../../data/raw-data/meds'

df = pd.read_csv(compressed_file, sep=',')
print(df.columns.tolist())

df['Last Updated (YYYY-MM-DD HH:MM:SS)'] = pd.to_datetime(df['Last Updated (YYYY-MM-DD HH:MM:SS)'], errors='coerce')

filtered = df[
    (df['File'].str.endswith('.pdf')) &
    (df['Last Updated (YYYY-MM-DD HH:MM:SS)'] >= '2024-01-01')
]


top200 = filtered.head(200)

for i, row in top200.iterrows():
    file_path = row['File']
    url = f"https://ftp.ncbi.nlm.nih.gov/pub/pmc/{file_path}"
    file_name = os.path.basename(file_path)
    out_path = os.path.join(output_dir, file_name)

    try:
        print(f"Downloading ({i+1}/200): {file_name}")
        urllib.request.urlretrieve(url, out_path)
    except Exception as e:
        print(f"Error downloading {file_name}: {e}")

print("Finished downloading 200 files.")
