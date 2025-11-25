import getpass
import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
#from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.embeddings import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain.agents import create_agent
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.agents.middleware import dynamic_prompt, ModelRequest



load_dotenv()


file_path = "sample.pdf"
loader = PyPDFLoader(file_path)

docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500, chunk_overlap=150, add_start_index=True
)
all_splits = text_splitter.split_documents(docs)

print(len(all_splits))
model = init_chat_model("google_genai:gemini-2.5-flash-lite")

#embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
embeddings = OllamaEmbeddings(model="nomic-embed-text")
vector_store = Chroma(
    collection_name="example_collection",
    embedding_function=embeddings,
    persist_directory="./chroma_langchain_db",  # Where to save data locally, remove if not necessary
)

print(f"Split blog post into {len(all_splits)} sub-documents.")

document_ids = vector_store.add_documents(documents=all_splits)

# ====================================================================
# Indexing complete, now you can use the vector_store for retrieval or other operations.
# ====================================================================


