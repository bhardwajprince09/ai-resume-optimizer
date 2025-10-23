import os
import pdfplumber
import docx
from tqdm import tqdm
from openai import OpenAI
import chromadb
from chromadb.config import Settings
import re
from collections import Counter
from google.colab import files
from google.colab import userdata

# Set API Key
os.environ['OPENAI_API_KEY'] = userdata.get('OPENAI_API_KEY')

EMBED_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o-mini"

# Init OpenAI client
client = OpenAI()

# Init Chroma
CHROMA_DIR = "./chroma_store"
chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
COLLECTION_NAME = "resume_opt"

# Text Extraction
def extract_text_from_pdf(path):
    text_parts = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text_parts.append(page.extract_text() or "")
    return "\n".join(text_parts)

def extract_text_from_docx(path):
    doc = docx.Document(path)
    return "\n".join(p.text for p in doc.paragraphs)

def extract_text(path, filename):
    if filename.lower().endswith(".pdf"):
        return extract_text_from_pdf(path)
    elif filename.lower().endswith(".docx"):
        return extract_text_from_docx(path)
    else:
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()

# Chunking
def chunk_text(text, chunk_size=500, overlap=50):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i:i+chunk_size]
        chunks.append(" ".join(chunk))
        i += chunk_size - overlap
    return [c.strip() for c in chunks if c.strip()]

# Embeddings
def get_embedding(text):
    resp = client.embeddings.create(model=EMBED_MODEL, input=text)
    return resp.data[0].embedding

# Vector DB functions
def get_collection():
    if COLLECTION_NAME in [c.name for c in chroma_client.list_collections()]:
        return chroma_client.get_collection(COLLECTION_NAME)
    return chroma_client.create_collection(COLLECTION_NAME)

def add_documents(texts, metadatas, embeddings):
    col = get_collection()
    ids = [f"doc_{i}" for i in range(col.count() or 0, (col.count() or 0) + len(texts))]
    col.add(ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings)

def query_top_k(text_embedding, k=5):
    col = get_collection()
    res = col.query(query_embeddings=[text_embedding], n_results=k, include=['metadatas','documents'])
    return res['documents'][0], res['metadatas'][0]

# ATS score
def extract_keywords(text):
    text = text.lower()
    tokens = re.findall(r'\b[a-z0-9\+\-#]+\b', text)
    return Counter(tokens)

def simple_ats_score(resume_text, jd_text):
    jd_kw = set(list(extract_keywords(jd_text).keys()))
    resume_kw = set(list(extract_keywords(resume_text).keys()))
    matched = jd_kw.intersection(resume_kw)
    if not jd_kw:
        return 0, []
    score = int((len(matched) / len(jd_kw)) * 100)
    missing = list(jd_kw - resume_kw)
    return score, missing[:20]

# LLM generation
def generate_suggestions(jd_chunks, resume_chunks):
    prompt = f"""
You are a resume optimisation assistant.

Job description:
{jd_chunks}

Candidate resume:
{resume_chunks}

Tasks:
1) Missing skills from resume based on JD.
2) Suggested rewrites to match JD keywords.
3) A revised professional summary.
4) ATS match score and reasons.
"""
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role":"user","content":prompt}],
        temperature=0.0,
        max_tokens=700
    )
    return resp.choices[0].message.content

    print("Upload Resume File:")
resume_file = files.upload()
resume_filename = list(resume_file.keys())[0]
resume_path = resume_filename

print("Upload Job Description File (or skip and paste text in next cell):")
jd_file = files.upload()
jd_filename = list(jd_file.keys())[0] if jd_file else None
jd_path = jd_filename if jd_file else None

if jd_path:
    jd_text = extract_text(jd_path, jd_filename)
else:
    jd_text = input("Paste job description here: ")

resume_text = extract_text(resume_path, resume_filename)

resume_chunks = chunk_text(resume_text, chunk_size=400, overlap=50)
jd_chunks = chunk_text(jd_text, chunk_size=400, overlap=50)

resume_embs = [get_embedding(c) for c in tqdm(resume_chunks, desc="Embedding resume")]
jd_embs = [get_embedding(c) for c in tqdm(jd_chunks, desc="Embedding JD")]

add_documents(resume_chunks, [{'source':'resume'}]*len(resume_chunks), resume_embs)
add_documents(jd_chunks, [{'source':'jd'}]*len(jd_chunks), jd_embs)

query_emb = get_embedding(" ".join(jd_chunks))
retrieved_resume_docs, _ = query_top_k(query_emb, k=5)
retrieved_jd_docs, _ = query_top_k(query_emb, k=5)

ats_score, missing_kw = simple_ats_score(resume_text, jd_text)
print(f"ATS Score: {ats_score}/100")
print(f"Top Missing Keywords: {missing_kw}")

print("\nGenerating Suggestions...\n")
suggestions = generate_suggestions("\n".join(retrieved_jd_docs), "\n".join(retrieved_resume_docs))
print(suggestions)

