import os
from dotenv import load_dotenv, find_dotenv
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch

# Automatically find .env at the project root level
load_dotenv(find_dotenv())

# Configuration
MODEL_NAME = "gpt2"
HF_TOKEN = os.getenv("HF_TOKEN")

if not HF_TOKEN:
    print("Warning: HF_TOKEN not found in .env. Proceeding using public Hugging Face access.")

# Fixed: Standard GPT-2 hard limit is 1024 tokens
MAX_CONTEXT_TOKENS = 1024
MAX_NEW_TOKENS = 256
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Initialize model components
tokenizer = GPT2Tokenizer.from_pretrained(
    MODEL_NAME,
    token=HF_TOKEN,
    padding_side="left",
    truncation_side="left"
)
tokenizer.pad_token = tokenizer.eos_token

model = GPT2LMHeadModel.from_pretrained(
    MODEL_NAME,
    token=HF_TOKEN
).to(DEVICE)


def chat_with_gpt2(instruction, context, query):
    """
    Generates responses following specific instructions with context
    """
    try:
        # Construct the full prompt
        full_prompt = (
            f"Instruction: {instruction}\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Answer:"
        )

        # Fixed: Dynamic padding instead of forcing max_length
        inputs = tokenizer(
            full_prompt,
            return_tensors="pt",
            max_length=MAX_CONTEXT_TOKENS - MAX_NEW_TOKENS,  # Leaves room for generated tokens
            truncation=True,
            padding=True
        ).to(DEVICE)

        input_length = inputs.input_ids.shape[1]

        # Generate response
        outputs = model.generate(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.2,
            pad_token_id=tokenizer.eos_token_id
        )

        # Fixed: Slice output tensor to decode ONLY newly generated tokens
        generated_tokens = outputs[0][input_length:]
        answer = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

        return answer

    except Exception as e:
        return f"Error: {str(e)}"


# Example usage:
if __name__ == "__main__":
    instruction = "Answer the query using ONLY the following context. If the answer isn't in the context, say 'I don't know'."
    context = "I saw my fellow pupils marching in Hitler Youth uniforms..."
    query = "What did the narrator observe about their classmates?"

    response = chat_with_gpt2(
        instruction=instruction,
        context=context,
        query=query
    )
    print(response)