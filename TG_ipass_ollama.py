import streamlit as st
import sqlite3
import pandas as pd
import PyPDF2

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain_community.llms import Ollama  # Add this import
from langchain_community.embeddings import OllamaEmbeddings  # Add this import

import os

# -----------------------
# 1. Load TG-iPASS CSV into SQLite
# -----------------------
def load_csv_to_sqlite(csv_file, db_file="tg_ipass.db"):
    conn = sqlite3.connect(db_file)
    df = pd.read_csv(csv_file)
    df.to_sql("tg_ipass", conn, if_exists="replace", index=False)
    return conn

# -----------------------
# 2. Query structured data
# -----------------------
def query_industry_data(conn, sector, district):
    query = f"""
    SELECT year, investment_amount, approvals, employment
    FROM tg_ipass
    WHERE sector LIKE '%{sector}%' AND district LIKE '%{district}%'
    ORDER BY year;
    """
    return pd.read_sql_query(query, conn)

# -----------------------
# 3. Load PDFs into FAISS
# -----------------------
def build_vectorstore_openai(pdf_texts, persist=False):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = splitter.create_documents(pdf_texts)

    embeddings = OpenAIEmbeddings(openai_api_key='xxxxxxxxxx')
    vectorstore = FAISS.from_documents(docs, embeddings)

    return vectorstore

def build_vectorstore(pdf_texts, persist=False):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = splitter.create_documents(pdf_texts)

    # Use Ollama for embeddings (e.g., llama2, mistral, etc.)
    embeddings = OllamaEmbeddings(model="nomic-embed-text")  # You can change to "mistral", "phi3", etc.
    vectorstore = FAISS.from_documents(docs, embeddings)

    return vectorstore    

# -----------------------
# 4. Build QA chain for PDFs
# -----------------------
def build_pdf_qa_openai(vectorstore):
    llm = ChatOpenAI(openai_api_key='xxxxxxxxxx', temperature=0)
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        chain_type="stuff"
    )
    return qa

def build_pdf_qa(vectorstore):
    # Use Ollama with a local model (e.g., llama2, mistral, phi3, etc.)
    llm = Ollama(model="llama2")  # You can change to "mistral", "phi3", etc.
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        chain_type="stuff"
    )
    return qa    

# -----------------------
# 5. Streamlit UI
# -----------------------
def main():
    st.title("💡 Telangana Investment Opportunity Finder")

    # Upload CSV & PDF
    csv_file = st.file_uploader("Upload TG-iPASS CSV", type=["csv"])
    pdf_texts = []

    #pdf_input = st.text_area("Paste extracted text from policy PDFs here (demo).")
    pdf_file = st.file_uploader("Upload Policy PDF", type=["pdf"])

    if csv_file and pdf_file:
        conn = load_csv_to_sqlite(csv_file)
        # Extract text from uploaded PDF
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        pdf_text = ""
        for page in pdf_reader.pages:
            pdf_text += page.extract_text() or ""
        pdf_texts.append(pdf_text)

        vectorstore = build_vectorstore(pdf_texts)
        pdf_qa = build_pdf_qa(vectorstore)

        user_query = st.text_input("Ask about sector & location", placeholder="Eg. Textile unit in Warangal")

        if st.button("Find Opportunities") and user_query:
            # Simple intent extraction (demo)
            # Ideally use NER / regex / small LLM call
            words = user_query.split()
            sector = words[0]  # crude extraction
            district = words[-1]

            # Query structured DB
            #df = query_industry_data(conn, sector, district)

            # Query PDF RAG
            pdf_answer = pdf_qa.run(user_query)

            # Generate Final Answer
            st.subheader("📊 Data Insights")
            #if not df.empty:
                #st.dataframe(df)
            #else:
                #st.write("No structured data found for this sector/district.")

            st.subheader("📜 Policy Insights")
            st.write(pdf_answer)

if __name__ == "__main__":
    main()
