from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv()

file_path = "sample.pdf"
loader = PyPDFLoader(file_path)

docs = loader.load()


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500, chunk_overlap = 150, add_start_index=True
)
all_splits = text_splitter.split_documents(docs)

embeddings = OllamaEmbeddings(model="nomic-embed-text")
vector_store = Chroma(
    collection_name="collection_1",
    embedding_function=embeddings,
    persist_directory="./chroma_langgraph_db",  # Where to save data locally, remove if not necessary
)
document_ids = vector_store.add_documents(documents=all_splits)

