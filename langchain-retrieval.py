# query_agent.py

import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_community.embeddings import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain.agents import create_agent
from langchain.agents.middleware import dynamic_prompt, ModelRequest

# --- Configuration ---
load_dotenv()
CHROMA_DB_DIR = "./chroma_langchain_db" # Must match index.py
OLLAMA_MODEL = "nomic-embed-text"    # Must match index.py
# ---------------------

# 1. Initialize Embeddings and Load Vector Store
print("Initializing Ollama embeddings for retrieval...")
embeddings = OllamaEmbeddings(
    model=OLLAMA_MODEL
)

print(f"Loading Chroma DB from: {CHROMA_DB_DIR}...")
# The vector store is loaded from disk, using the same embedding function
vector_store = Chroma(
    collection_name="example_collection",
    embedding_function=embeddings,
    persist_directory=CHROMA_DB_DIR,
)

# 2. Define Dynamic Prompt Middleware for RAG
@dynamic_prompt
def prompt_with_context(request: ModelRequest) -> str:
    """Inject context from the vector store into the model request."""
    # The last message is the user's query
    last_query = request.state["messages"][-1].text
    
    # Perform retrieval (Similarity Search)
    print(f"\nSearching vector store for query: '{last_query.splitlines()[0]}...'")
    retrieved_docs = vector_store.similarity_search(last_query, k=3) # Retrieve top 3 documents

    docs_content = "\n\n".join(doc.page_content for doc in retrieved_docs)

    system_message = (
        "You are a helpful assistant. Use the following context in your response. "
        "If the context doesn't contain the answer, state that you cannot find the information."
        f"\n\n--- CONTEXT ---\n{docs_content}\n--- END CONTEXT ---"
    )

    return system_message

# 3. Initialize Generative Model and Agent
print("Initializing generative model (Gemini-2.5-Flash-Lite)...")
model = init_chat_model("google_genai:gemini-2.5-flash-lite")

agent = create_agent(model, tools=[], middleware=[prompt_with_context])

# 4. Run the Query
query = (
    "what is the overall workflow of this system?\n\n"
)
print("\n--- Agent Query Start ---")
print(f"Query: {query}")

# Stream the response
for event in agent.stream(
    {"messages": [{"role": "user", "content": query}]},
    stream_mode="values",
):
    event["messages"][-1].pretty_print()
    
print("\n--- Agent Query End ---\n")