from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from groq import Groq
from pathlib import Path
from dotenv import load_dotenv
import streamlit as st
import pandas as pd
import warnings
import spacy
import re
import os
warnings.filterwarnings("ignore")

load_dotenv()

nlp = spacy.load("en_core_web_sm")

folder_path = Path("corpus")
groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

documents = []
filenames = []
for filename in os.listdir(folder_path):
    if filename.endswith('.txt'):
        with open(os.path.join(folder_path, filename), "r", encoding = "utf-8") as f:
            raw = f.read()
            cleaned = re.sub(r'[\n\t\r]+', ' ', raw)
            cleaned = re.sub(r'[•·⁃\uf0b7\uf0d8\xa0\uf0b7]+', ' ', cleaned)
            cleaned = re.sub(r'\s+', ' ', cleaned).strip()
            documents.append(cleaned)
            filenames.append(filename.split(".")[0])

def chunk_by_lecture(text: str, filename: str):
    chunks = re.split(r'(?=Lecture\s+\d+)', text, flags=re.IGNORECASE)
    
    chunk_texts = []
    chunk_names = []
    
    for chunk in chunks:
        match = re.match(r'Lecture\s+(\d+)', chunk, flags=re.IGNORECASE)
        if match:
            lecture_num = match.group(1)
            chunk_names.append(f"{filename} lecture_{lecture_num}")
        else:
            chunk_names.append(f"{filename} intro")
    
        chunk_texts.append(chunk)
    
    return chunk_texts, chunk_names

all_chunks = []
all_chunk_names = []

for filename, doc in zip(filenames, documents):
    chunks, names = chunk_by_lecture(doc, filename)
    all_chunks.extend(chunks)
    all_chunk_names.extend(names)

def tokenize(text: str):

    pattern = re.compile(r'\b[a-zA-Z][a-zA-Z0-9]{2,}\b')
    filtered = ' '.join(pattern.findall(text))

    doc = nlp(filtered)
    tokens = [token.lemma_.lower() for token in doc if not token.is_stop]

    return tokens

tfidf = TfidfVectorizer(
    tokenizer = tokenize,
    ngram_range=(1,3)
)

term_doc = tfidf.fit_transform(all_chunks)

vocab = tfidf.get_feature_names_out()

term_doc_df = pd.DataFrame(term_doc.toarray(), columns = vocab, index = all_chunk_names)

def search(query: str, tfidf: TfidfVectorizer, tfidf_matrix: pd.DataFrame, filenames: list[str], chunks: list[str]):

    query_vec = tfidf.transform([query])

    similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()

    top_doc = similarities.argsort()[::-1][0]

    retrieved_context = chunks[top_doc]

    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": "You are a helpful study assistant. Answer the users question using ONLY the provided context."
                "If the answer isnt in the context, say so clearly."
                "Be very concise."},
            {"role": "user", "content": f"Context:\n{retrieved_context}\n\nQuestion: {query}"}
        ]
    )

    return response.choices[0].message.content

st.title("Lecture Notes Assistant")
st.caption("Note: Answers are grounded solely on my lecture notes")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

if query := st.chat_input("Hey Utkarsh, ask me a question on your lecture notes..."):
    st.chat_message("user").write(query)
    st.session_state.messages.append({"role": "user", "content": query})

    with st.spinner("Searching your notes..."):
        answer = search(query, tfidf, term_doc_df, all_chunk_names, all_chunks)

    st.chat_message("assistant").write(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})