from langchain_groq import ChatGroq
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from src.config import GROQ_API_KEY

def build_rag_chain(vector_db):
    print("Mounting Groq Language Model...")
    
    # Updated to point to Groq's active Llama 3.1 model
    llm = ChatGroq(
        model="llama-3.1-8b-instant", 
        temperature=0,
        api_key=GROQ_API_KEY
    )
    
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})
    
    system_instruction = (
        "You are a technical data orchestration assistant. Read the retrieved document context below "
        "and answer the user's query with high accuracy. If the context does not contain "
        "the information, state that clearly without generating speculative data.\n\n"
        "Context:\n{context}"
    )
    
    prompt_blueprint = ChatPromptTemplate.from_messages([
        ("system", system_instruction),
        ("human", "{input}"),
    ])
    
    print("Assembling processing pipelines...")
    document_chain = create_stuff_documents_chain(llm, prompt_blueprint)
    rag_chain = create_retrieval_chain(retriever, document_chain)
    
    return rag_chain