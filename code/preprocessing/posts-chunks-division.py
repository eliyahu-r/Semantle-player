import os

source_chunk_sizes = {'AJ': 25, 'BBC': 799, 'JP': 675, 'NYT': 155}


def infer_source(filename):
    for key in source_chunk_sizes:
        if key in filename:
            return key
    return None


def split_by_word_count(words, chunk_size):
    return [' '.join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]


def split_all_texts_to_chunks_by_source(input_dir, output_dir):
    for filename in os.listdir(input_dir):
        if not filename.endswith('.txt'):
            continue

        source = infer_source(filename)
        if not source:
            print(f"Skipped {filename}: unknown source.")
            continue

        chunk_size = source_chunk_sizes[source]
        input_path = os.path.join(input_dir, filename)
        base_name = os.path.splitext(filename)[0]

        with open(input_path, 'r', encoding='utf-8') as f:
            content = f.read()
            words = content.split()
            chunks = split_by_word_count(words, chunk_size)

        for i, chunk in enumerate(chunks, 1):
            output_filename = f"{base_name}_{i}.txt"
            output_path = os.path.join(output_dir, output_filename)
            with open(output_path, 'w', encoding='utf-8') as out_file:
                out_file.write(chunk)

    print(f"Done. All chunks saved to: {output_dir}")


split_all_texts_to_chunks_by_source('../../data/text-data/posts', '../../data/chunks/posts')
