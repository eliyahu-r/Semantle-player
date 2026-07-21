import os


def split_all_texts_to_chunks(input_dir, output_dir):
    for filename in os.listdir(input_dir):
        if not filename.endswith('.txt'):
            continue

        input_path = os.path.join(input_dir, filename)
        base_name = os.path.splitext(filename)[0]

        with open(input_path, 'r', encoding='utf-8') as f:
            content = f.read()

        chunks = [chunk.strip() for chunk in content.split('\n\n') if chunk.strip()]

        for i, chunk in enumerate(chunks, 1):
            output_filename = f"{base_name}_{i}.txt"
            output_path = os.path.join(output_dir, output_filename)
            with open(output_path, 'w', encoding='utf-8') as out_file:
                out_file.write(chunk)

    print(f"Completed. Created chunks in: {output_dir}")


split_all_texts_to_chunks('../../data/text-data/meds', '../../data/chunks/meds')
