from langgraph.graph import MessagesState, StateGraph, START, END
from langgraph.prebuilt import tools_condition # NOTE: ToolNode is removed
from langchain.chat_models import init_chat_model
from langchain_chroma import Chroma
from pydantic import BaseModel, Field
from typing import Literal
from langchain.messages import HumanMessage, ToolMessage
from langchain_core.messages import convert_to_messages
from langchain_community.embeddings import OllamaEmbeddings
from dotenv import load_dotenv

load_dotenv()

# --- Configuration & Initialization ---
embeddings = OllamaEmbeddings(model="nomic-embed-text")
response_model = init_chat_model("google_genai:gemini-2.5-flash-lite", temperature=0)
grader_model = init_chat_model("google_genai:gemini-2.5-flash-lite", temperature=0)
vector_store = Chroma(
    collection_name="collection_1",
    embedding_function=embeddings,
    persist_directory="./chroma_langgraph_db",
)
retriever = vector_store.as_retriever()
# =====================================================================
# REMOVED: create_retriever_tool and retriever_tool definition
# =====================================================================

def generate_query_or_respond(state: MessagesState):
    """Call the model to generate a response (deciding whether to call the tool or respond)."""
    # The LLM needs the tool definition to decide whether to call it.
    # We define a mock BaseTool structure for binding, based on the previous definition.
    # Note: Using a string name that matches the one the LLM expects ("retrieve_readme_content") is crucial.
    mock_retriever_tool = {
        "type": "function",
        "function": {
            "name": "retrieve_readme_content",
            "description": "Search and return information from the nike.pdf file. Always use this tool if you need information from the project files.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "The search query to retrieve relevant documents."}},
                "required": ["query"],
            },
        },
    }
    
    response = (
        response_model
        .bind_tools([mock_retriever_tool]).invoke(state["messages"])  
    )
    return {"messages": [response]}


# =====================================================================
# ⭐ NEW: Custom Retrieval Node Function (Replaces ToolNode)
# =====================================================================

def retrieve_content(state: MessagesState):
    """Retrieves content by directly calling the retriever and returns it as a ToolMessage."""
    
    last_message = state["messages"][-1]
    
    # 1. Extract tool call arguments from the Assistant's message
    if not last_message.tool_calls:
        raise ValueError("Retrieve node called without a tool call.")
        
    tool_call = last_message.tool_calls[0]
    query = tool_call["args"]["query"]
    tool_call_id = tool_call["id"]
    
    print(f"\n---Executing Manual Retrieval for query: '{query}'---")
    
    # 2. Call the retriever directly
    docs = retriever.invoke(query)
    
    # 3. Format the documents into a single string
    context = "\n\n".join(doc.page_content for doc in docs)
    
    # 4. Return the result as a ToolMessage (to complete the tool call in the conversation history)
    tool_message = ToolMessage(content=context, tool_call_id=tool_call_id)
    
    return {"messages": [tool_message]}


# ... (GradeDocuments class and grade_documents function remain the same) ...

GRADE_PROMPT = """You are a grader assessing relevance of a retrieved document to a user question. \n 
Here is the retrieved document: \n\n {context} \n\n
Here is the user question: {question} \n
If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. \n
Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."""

class GradeDocuments(BaseModel):  
    # ... (GradeDocuments definition) ...
    binary_score: str = Field(
        description="Relevance score: 'yes' if relevant, or 'no' if not relevant"
    )

def grade_documents(
    state: MessagesState,
) -> Literal["generate_answer", "rewrite_question"]:
    """Determine whether the retrieved documents are relevant to the question."""
    # Ensure the first message is the user's question, and the last is the tool output (context)
    question = state["messages"][0].content
    context = state["messages"][-1].content 

    prompt = GRADE_PROMPT.format(question=question, context=context)
    response = (
        grader_model
        .with_structured_output(GradeDocuments).invoke(  
            [{"role": "user", "content": prompt}]
        )
    )
    score = response.binary_score
    print(f"--- Document Grader Score: {score} ---")
    if score == "yes":
        return "generate_answer"
    else:
        return "rewrite_question"

# ... (rewrite_question function remains the same) ...

REWRITE_PROMPT = """
 Look at the input and try to reason about the underlying semantic intent / meaning.\n
    Here is the initial question:
    \n ------- \n
    {question}
    \n ------- \n
    Formulate an improved question:
"""

def rewrite_question(state: MessagesState):
    """Rewrite the original user question."""
    messages = state["messages"]
    question = messages[0].content
    prompt = REWRITE_PROMPT.format(question=question)
    response = response_model.invoke([{"role": "user", "content": prompt}])
    print(f"--- Rewritten Question: {response.content.strip()} ---")
    return {"messages": [HumanMessage(content=response.content)]}

# ... (generate_answer function remains the same) ...

GENERATE_PROMPT ="""You are an assistant for question-answering tasks.
    Use the following pieces of retrieved context to answer the question.\n 
    "If the context doesn't contain the answer, state that you cannot find the information."
    Question: {question} \n
    Context: {context}"""

def generate_answer(state: MessagesState):
    """Generate an answer."""
    question = state["messages"][0].content
    context = state["messages"][-1].content
    prompt = GENERATE_PROMPT.format(question=question, context=context)
    response = response_model.invoke([{"role": "user", "content": prompt}])
    return {"messages": [response]}


# =====================================================================
# Assemble the Graph
# =====================================================================

workflow = StateGraph(MessagesState)

# Define the nodes (using the custom retrieve_content function)
workflow.add_node("generate_query_or_respond", generate_query_or_respond)
workflow.add_node("retrieve", retrieve_content) # ⭐ UPDATED NODE DEFINITION
workflow.add_node("rewrite_question", rewrite_question)
workflow.add_node("generate_answer", generate_answer)

workflow.add_edge(START, "generate_query_or_respond")

# Decide whether to retrieve (based on the LLM's tool call)
workflow.add_conditional_edges(
    "generate_query_or_respond",
    tools_condition,
    {
        "tools": "retrieve",
        END: END,
    },
)

# Edges taken after the `retrieve` node is called.
workflow.add_conditional_edges(
    "retrieve",
    grade_documents,
    {
        "generate_answer": "generate_answer", # ⭐ CORRECTED: Added missing edge
        "rewrite_question": "rewrite_question",
    }
)
workflow.add_edge("generate_answer", END)
workflow.add_edge("rewrite_question", "generate_query_or_respond")

# Compile
graph = workflow.compile()

print("\n--- Starting Agentic RAG Graph Stream ---")
for chunk in graph.stream(
    {
        "messages": [
            {
                "role": "user",
                "content": "what is the tech stack used in this project?\n\n",
            }
        ]
    }
):
    for node, update in chunk.items():
        print(f"\nUpdate from node: {node}")
        update["messages"][-1].pretty_print()
    
print("\n--- Graph Stream Complete ---")