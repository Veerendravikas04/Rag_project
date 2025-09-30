import json
import numpy as np
from sentence_transformers import SentenceTransformer 
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import faiss


#loaded the data from docs.jsonl a
docs = []
with open("C:/Users/Perso/Desktop/lavanyapattabathuni32@gmail.com/lavanyapattabathuni32@gmail.com/data/corpus/docs.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        docs.append(json.loads(line))
doc_texts = [doc['text'] for doc in docs]
doc_ids = [doc['id'] for doc in docs]


# load the questions from questions.json
with open("C:/Users/Perso/Desktop/lavanyapattabathuni32@gmail.com/lavanyapattabathuni32@gmail.com/data/corpus/questions.json", "r", encoding="utf-8") as f:
    questions = json.load(f)

print(f"Loaded {len(docs)} documents")
print(f"Loaded {len(questions)} questions")


# loaded the emqbedding model and encoded the documents
print("Loading embedding model...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
doc_embeddings = embedding_model.encode(
    doc_texts,
    convert_to_numpy=True,
    normalize_embeddings=True
)
print(f"Document embeddings shape: {doc_embeddings.shape}")


# building the fiass index for vector search and used fiass for vector storage and search
embedding_dim = doc_embeddings.shape[1]
index = faiss.IndexFlatIP(embedding_dim) 
index.add(doc_embeddings.astype(np.float32))
print(f"FAISS index created with {index.ntotal} vectors")


# load the tinyllama model and tokenizer for generating answers 
print("Loading LLM model...")
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tokenizer = AutoTokenizer.from_pretrained(model_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

llm_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    torch_dtype=torch.float32
)
print("Models loaded successfully!")


# doing the rag process and generating the answers from the input questions  and storing the results in a list
simple_results = []

for i, q in enumerate(questions):
    question_id = q['id']
    question_text = q['question']

    # enocoded the input question to get the embedding
    query_embedding = embedding_model.encode(
        [question_text],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # retrive the top 3 elements from the fiass index and do the cosine similarity search
    k = 3
    scores, indices = index.search(query_embedding.astype(np.float32), k)
    retrieved_docs = [doc_texts[idx] for idx in indices[0]]
    context = "\n\n".join(retrieved_docs)

    # this is the prompt template for generating the answer from the llm model
    prompt = f"""You are an AI assistant. Answer the question strictly based on the context below. 
- Only provide one short sentence or phrase as the answer.
- Do not add explanations, examples, or extra information.
- Do not write 'Solution' or other text.
- Answer only if the information exists in the context.

Context:
{context}

Question: {question_text}

Answer concisely:"""

    # this is the generation part where we generate the answer from the llm model using the prompt
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(llm_model.device)
    with torch.no_grad():
        outputs = llm_model.generate(
            **inputs,
            max_new_tokens=50,
            do_sample=False, 
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    
    full_answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    answer = full_answer.replace(prompt, "").strip()
    if answer.lower().startswith("answer:"):
        answer = answer[len("answer:"):].strip()
    answer = answer.split("\n")[0] 

    # attaching the results to the list
    simple_results.append({
        'id': question_id,
        'question': question_text,
        'answer': answer
    })

    print(f"Processed {i+1}/{len(questions)}: {question_id}")


# saving the results to a json file in the submissions folder

with open("C:/Users/Perso/Desktop/lavanyapattabathuni32@gmail.com/lavanyapattabathuni32@gmail.com/submission/rag_answers.json", "w", encoding='utf-8') as f:
    json.dump(simple_results, f, indent=2, ensure_ascii=False)

print("Processing complete!")
