import os
from dotenv import load_dotenv
from groq import Groq

from embedder import get_chroma_collection, query_chunks

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
client = Groq(api_key=api_key)

MODEL_NAME = "llama-3.3-70b-versatile"  # fast, free-tier friendly Groq model


def build_prompt(question: str, context_chunks: list[str]) -> str:
    """Combine the retrieved chunks and the question into a single prompt."""
    context = "\n\n---\n\n".join(context_chunks)

    prompt = f"""You are a helpful assistant answering questions based ONLY on the context below.
If the answer is not contained in the context, say "I don't know based on the provided document."
Do not use outside knowledge.

Context:
{context}

Question: {question}

Answer:"""
    return prompt


def ask_question(question: str, collection, top_k: int = 3) -> str:
    """Retrieve relevant chunks, build a grounded prompt, and get Groq's answer."""
    relevant_chunks = query_chunks(question, collection, top_k=top_k)
    prompt = build_prompt(question, relevant_chunks)

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.2,  # lower = more focused/less creative, good for factual Q&A
    )
    return response.choices[0].message.content


def ask_general_question(question: str, history: list[dict] | None = None) -> str:
    """
    Answer a question directly with the LLM, with no document retrieval involved.
    `history` is an optional list of {"role": "user"/"assistant", "content": ...}
    from earlier turns, so the model has conversational context.
    """
    messages = list(history) if history else []
    messages.append({"role": "user", "content": question})

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.7,  # higher = more natural/creative for open-ended chat
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    collection = get_chroma_collection()

    test_question = "What is the Consensus-Based Bundle Algorithm?"
    print(f"Question: {test_question}\n")

    answer = ask_question(test_question, collection)
    print("Answer:")
    print(answer)