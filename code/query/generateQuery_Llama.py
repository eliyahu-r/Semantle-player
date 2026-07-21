import os
import re
import torch
import time
from dotenv import load_dotenv, find_dotenv
from transformers import AutoTokenizer, AutoModelForCausalLM

# ------------------------
# ENVIRONMENT & KEYS SETUP
# ------------------------
# Automatically search up the directory tree to locate .env at the project root
load_dotenv(find_dotenv())

hf_token = os.getenv("HF_TOKEN")

if not hf_token:
    raise ValueError(
        "HF_TOKEN not found! Ensure your .env file exists in the project root "
        "and contains: HF_TOKEN=hf_..."
    )

# ------------------------
# MODEL & DEVICE SETUP
# ------------------------
model_name = "meta-llama/Llama-3.2-1B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    token=hf_token
)

if tokenizer.pad_token is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
print(f"Model loaded on: {device}")

# ------------------------
# CONSTANTS
# ------------------------
SYSTEM_PROMPT = "You are a helpful assistant. Provide detailed, thoughtful, and well-explained answers."


# ------------------------
# HELPER FUNCTIONS
# ------------------------

def split_prompt_chunks(prompt):
    """Splits input into chunks using separator."""
    separator = "---------------------------"
    chunks = prompt.split(separator)
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def process_chunk(chunk, max_length=10000):
    """Processes a single chunk with the LLM."""
    print("\n" + "=" * 50)
    print("PROCESSING CHUNK WITH LLM:")
    print("-" * 50)
    print(chunk[:2000] + "..." if len(chunk) > 2000 else chunk)
    print("-" * 50)
    print(f"Prompt length: {len(chunk)} characters")
    print("=" * 50 + "\n")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": chunk}
    ]
    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    input_ids = tokenizer(formatted_prompt, return_tensors="pt").to(device)

    try:
        start_time = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **input_ids,
                max_new_tokens=min(3000, int(max_length * 0.3)),
                temperature=0.5,
                pad_token_id=tokenizer.eos_token_id
            )
        elapsed = time.time() - start_time
        print(f"LLM processing completed in {elapsed:.2f} seconds")

        response_ids = outputs[0][input_ids.input_ids.shape[1]:]
        return tokenizer.decode(response_ids, skip_special_tokens=True).strip()
    except Exception as e:
        print(f"Processing Error: {str(e)}")
        return "Error processing prompt."


# ------------------------
# MAIN FUNCTIONS
# ------------------------

def chat_with_llama(context, user_query, max_length=10000, top_k=3):
    """Processes context chunks with the LLM without ranking."""
    print("\n" + "=" * 50)
    print("PROCESSING CONTEXT WITH LLM")
    print(f"Original context length: {len(context)} characters")

    chunks = split_prompt_chunks(context)

    all_answers = []
    for i, chunk in enumerate(chunks[:top_k]):
        print(f"\nProcessing chunk {i + 1}/{min(top_k, len(chunks))} (size: {len(chunk)} chars)")

        instruction = (
            "Answer the query using the following context. "
            "At the end of your response, add a 'Citations:' section that:\n"
            "1. Quotes exact phrases from the context that supported your answer\n"
            "2. Explains how each quote relates to the question\n"
            "If no relevant context exists, say 'I don't know'.\n\n"
            f"Context:\n{chunk}\n\nQuestion: {user_query}"
        )

        answer = process_chunk(instruction, max_length)

        formatted_answer = (
            f"=== Chunk {i + 1} ===\n"
            f"{answer}\n"
            f"{'-' * 40}\n"
        )
        all_answers.append(formatted_answer)

    return "\n".join(all_answers)


def chat_directly_with_llama(user_query, max_new_tokens=512, temperature=0.7):
    """Direct query (no chunking)."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query}
    ]
    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    input_ids = tokenizer(formatted_prompt, return_tensors="pt").to(device)

    try:
        with torch.no_grad():
            outputs = model.generate(
                **input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                pad_token_id=tokenizer.eos_token_id
            )
        response_ids = outputs[0][input_ids.input_ids.shape[1]:]
        return tokenizer.decode(response_ids, skip_special_tokens=True).strip()
    except Exception as e:
        print(f"Direct Query Error: {str(e)}")
        return f"Error: {str(e)}"