from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os

def create_or_load_vector_db(chunks, db_path):
    print("Initializing local HuggingFace embedding model...")
    # This downloads a free, highly efficient embedding model the first time it runs
    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    if os.path.exists(db_path):
        print("Loading existing FAISS database from local storage...")
        vector_db = FAISS.load_local(db_path, embedding_model, allow_dangerous_deserialization=True)
    else:
        print("Generating new embeddings and building FAISS index...")
        vector_db = FAISS.from_documents(chunks, embedding_model)
        vector_db.save_local(db_path)
        print("FAISS index saved locally.")
        
    return vector_db