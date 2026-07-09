import os
import urllib.request
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import PDF_FILE_PATH, CHUNK_SIZE, CHUNK_OVERLAP

def load_and_chunk_document():
    # Automatically download the file if the user forgets to put it there
    if not os.path.exists(PDF_FILE_PATH):
        print(f"'{PDF_FILE_PATH}' not found locally.")
        print("Downloading research document from ArXiv...")
        url = "https://arxiv.org/pdf/2401.07105"
        
        try:
            # Adding a user-agent header avoids getting blocked by servers
            opener = urllib.request.build_opener()
            opener.addheaders = [('User-agent', 'Mozilla/5.0')]
            urllib.request.install_opener(opener)
            
            urllib.request.urlretrieve(url, PDF_FILE_PATH)
            print("Download complete! File saved successfully.")
        except Exception as e:
            raise FileNotFoundError(
                f"Could not automatically download the document. Error: {e}. "
                f"Please manually download the PDF from {url} and save it as '{PDF_FILE_PATH}' in the root directory."
            )
    
    print(f"Loading {PDF_FILE_PATH}...")
    loader = PyPDFLoader(PDF_FILE_PATH)
    raw_documents = loader.load()
    
    print("Segmenting text into structural chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True
    )
    
    chunks = text_splitter.split_documents(raw_documents)
    print(f"Successfully generated {len(chunks)} document chunks.")
    return chunks