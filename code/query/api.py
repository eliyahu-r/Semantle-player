import warnings
import transformers
import torch
from functools import lru_cache
from transformers import T5Tokenizer, T5ForConditionalGeneration

warnings.filterwarnings("ignore")
transformers.logging.set_verbosity_error()
print("Loading LLM model...")


@lru_cache(maxsize=1)
def initialize_flan_model():
    """Load flan-t5-small model and tokenizer once"""
    local_path = "../../code/query/model2/"

    tokenizer = T5Tokenizer.from_pretrained(local_path)
    model = T5ForConditionalGeneration.from_pretrained(local_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return model, tokenizer


flan_model, flan_tokenizer = initialize_flan_model()
print("LLM model loaded successfully.\n\n")


def build_prompt_tk(all_results_texts, query):
    """
    Build a simple instruction-style prompt suitable for tk-instruct-small models
    """
    method_names = ["bm25", "w2v", "combined"]
    sections = []

    for method_name, results_text in zip(method_names, all_results_texts):
        chunks = [chunk.strip() for chunk in results_text.split('---------------------------') if chunk.strip()]
        structured = '\n'.join([f"{i+1}. {chunk}" for i, chunk in enumerate(chunks)])
        sections.append(f"{method_name.upper()} Results:\n{structured}")

    combined_retrieved = '\n\n'.join(sections)

    prompt = f"""Instruction: Answer the question using only the retrieved text below.
Input:
{combined_retrieved}

Question: {query}
Output:"""

    print(combined_retrieved)

    return prompt


def generate_response(model, tokenizer, prompt):
    """Generate response from flan-t5-small model"""
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=2048,
        truncation=True,
        padding=True
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=80,
            temperature=0.9,
            top_k=50,
            top_p=0.95,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id
        )

    full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    if "Answer:" in full_response:
        return full_response.split("Answer:")[-1].strip()
    return full_response.strip()


def flan_t5(all_results_texts, query):
    """Main function to process data and get response using flan-t5-small"""

    if isinstance(all_results_texts, str):
        all_results_texts = all_results_texts.split("---------------------------")
        all_results_texts = [text.strip() for text in all_results_texts if text.strip()]

    if len(all_results_texts) != 3:
        raise ValueError("Expected 3 separated sections (bm25, w2v, combined). Got: " + str(len(all_results_texts)))

    print("\t", "---" * 5, "TEXT RESULTS", "---" * 5)
    print(all_results_texts)

    prompt = build_prompt_tk(all_results_texts, query)
    response = generate_response(flan_model, flan_tokenizer, prompt)

    print("\t", "---" * 5, "RAW RESPONSE", "---" * 5)
    print(response)

    return response
