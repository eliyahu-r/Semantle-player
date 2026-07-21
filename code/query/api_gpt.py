from openai import OpenAI


def build_prompt(results_text, query):
    prompt = f"""You are given a user query and a set of relevant text passages retrieved from a knowledge base.
Your task is to answer the query **based only on the retrieved passages below**. Do not use external or prior knowledge.
Guidelines:
- Carefully read the query and the provided passages.
- Summarize the most relevant facts that address the query directly.
- If the answer requires interpreting or rephrasing information from the text, do so carefully, without adding any new
 facts.
- If the information is **clearly not available** in the retrieved passages, respond with:
  **"The answer is not available in the provided context."**
- Avoid repeating full passages or adding background knowledge.
**Query:**
{query}
**Retrieved Passages:**
{results_text}"""
    return prompt


def read_api_key(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        return file.read().strip()


api_key = "xxx"
client = OpenAI(api_key=api_key)
MODEL_NAME = "gpt-4-0125-preview"


def ask_gpt(prompt):
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a careful assistant. "
                    "Use only the information in the provided prompt. "
                    "You may summarize or interpret relevant facts from the passages, "
                    "but do not add external information or make assumptions not grounded in the text. "
                    "If no relevant information is found, respond with: "
                    "\"The answer is not available in the provided context.\""
                )
            },
            {"role": "user", "content": prompt}
        ],
        temperature=0.4,
        max_tokens=256,
    )
    return response.choices[0].message.content.strip()


def ask_llm2(all_results_texts, query):
    parts = all_results_texts.split("---------------------------")
    answers = []
    for part in parts:
        cleaned_part = part.strip()
        if not cleaned_part:
            continue
        prompt = build_prompt(cleaned_part, query)
        answer = ask_gpt(prompt)
        answers.append(answer)

    return '\n\n'.join(answers)


def ask_llm(all_results_texts, query):
    prompt = build_prompt(all_results_texts, query)
    print("--------------- PROMPT ---------------")
    print(prompt)
    answer = ask_gpt(prompt)
    return answer
