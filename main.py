from src.config import FAISS_DB_PATH
from src.ingest import load_and_chunk_document
from src.embed import create_or_load_vector_db
from src.generate import build_rag_chain

def run_pipeline():
    print("Initializing RAG")
    
    # Step 1: Ingestion
    chunks = load_and_chunk_document()
    
    # Step 2: Vectorization & Storage
    vector_db = create_or_load_vector_db(chunks, FAISS_DB_PATH)
    
    # Step 3: Engine Assembly
    rag_chain = build_rag_chain(vector_db)
    
    print("\nSystem online. Ready for queries.\n")
    
    # Step 4: Execution
    query = "Explain to me that what is the full document all about?"
    print(f"Executing Query: '{query}'\n")
    
    response = rag_chain.invoke({"input": query})
    
    print("System Output:")
    print(response["answer"])

if __name__ == "__main__":
    run_pipeline()