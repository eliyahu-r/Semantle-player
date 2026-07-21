import os
import re
import time  # For rate limit handling
from dotenv import load_dotenv, find_dotenv
from groq import Groq

# Automatically search up the directory tree to locate .env at the project root
load_dotenv(find_dotenv())

groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    raise ValueError(
        "GROQ_API_KEY not found! Ensure your .env file exists in the project root "
        "and contains: GROQ_API_KEY=gsk_..."
    )

client = Groq(api_key=groq_api_key)

SYSTEM_PROMPT = "You are a helpful assistant. Provide detailed, thoughtful, and well-explained answers."


def chat_directly_with_gemma(user_query, max_tokens=4096, temperature=0.7):
    print("\n" + "=" * 50)
    print("DIRECT QUERY TO GEMMA (NO CHUNK PROCESSING)")
    print(f"Query: {user_query}")

    # Gemma models on Groq perform best when system instructions are prepended to the user prompt
    combined_prompt = f"{SYSTEM_PROMPT}\n\nUser Question: {user_query}"

    messages = [
        {"role": "user", "content": combined_prompt}
    ]

    try:
        response = client.chat.completions.create(
            model="gemma2-9b-it",  # Fixed: Lowercase exact model ID
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"Direct Query Error: {str(e)}")
        return f"Error processing direct query: {str(e)}"


def split_prompt_chunks(prompt):
    separator = "---------------------------"
    chunks = prompt.split(separator)
    cleaned_chunks = [chunk.strip() for chunk in chunks if chunk.strip()]
    return cleaned_chunks


def chat_with_gemma(context, user_query, max_length=10000, top_k=3):
    instruction = (
        "Answer the query using the following context. "
        "At the end of your response, add a 'Citations:' section that:\n"
        "1. Quotes exact phrases from the context that supported your answer\n"
        "2. Explains how each quote relates to the question\n"
        "If no relevant context exists, say 'I don't know'.\n\n"
    )

    chunks = split_prompt_chunks(context)

    all_answers = []
    for i, chunk in enumerate(chunks[:top_k]):
        prompt = f"{instruction}Context:\n{chunk}\n\nQuestion: {user_query}"
        answer = process_chunk(prompt, max_length)

        formatted = (
            f"=== Chunk {i + 1} ===\n"
            f"{answer}\n"
            f"{'-' * 40}\n"
        )
        all_answers.append(formatted)

    return "\n".join(all_answers)


def process_chunk(chunk, max_length=10000):
    combined_prompt = f"{SYSTEM_PROMPT}\n\nTask:\n{chunk}"

    messages = [
        {"role": "user", "content": combined_prompt}
    ]

    try:
        start_time = time.time()
        response = client.chat.completions.create(
            model="gemma2-9b-it",  # Fixed: Lowercase exact model ID
            messages=messages,
            max_tokens=min(3000, int(max_length * 0.3)),
            temperature=0.3
        )
        elapsed = time.time() - start_time
        print(f"LLM API call completed in {elapsed:.2f} seconds")
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"API Error: {str(e)}")
        return "I encountered an error while processing your request."