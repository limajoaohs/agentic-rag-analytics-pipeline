import os
from typing import TypedDict, List
from google import genai
from langchain_core.documents import Document
from langchain_community.document_loaders import CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langgraph.graph import StateGraph, END

CSV_PATH = "data/data.csv"
CHROMA_DB_DIR = "data/chroma_db"

class AgentState(TypedDict):
    question: str
    documents: List[Document]
    generation: str

def ingest_data(csv_path: str = CSV_PATH, persist_dir: str = CHROMA_DB_DIR) -> Chroma:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"File not found at: {csv_path}")

    print(f"Loading data from: {csv_path}...")
    loader = CSVLoader(file_path=csv_path, encoding="utf-8")
    documents = loader.load()
    print(f"Success! {len(documents)} rows loaded from CSV.")

    print("Splitting text into smaller chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Success! {len(chunks)} chunks generated.")

    print("Initializing Google embeddings (models/gemini-embedding-001)...")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    print(f"Creating local Chroma vector store at: {persist_dir}...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir
    )
    
    print("Data ingestion completed and persisted successfully!")
    return vectorstore

def retrieve_node(state: AgentState) -> dict:
    print("Executing retrieve node...")
    question = state["question"]
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectorstore = Chroma(persist_directory=CHROMA_DB_DIR, embedding_function=embeddings)
    retriever = vectorstore.as_retriever()
    documents = retriever.invoke(question)
    return {"documents": documents}

def generate_node(state: AgentState) -> dict:
    print("Executing generate node...")
    question = state["question"]
    documents = state["documents"]
    
    context = "\n\n".join([doc.page_content for doc in documents])
    prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    
    client = genai.Client()
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    
    return {"generation": response.text}

def build_agent():
    workflow = StateGraph(AgentState)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("generate", generate_node)
    
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)
    
    return workflow.compile()

if __name__ == "__main__":
    if not os.getenv("GOOGLE_API_KEY") and not os.getenv("GEMINI_API_KEY"):
        print("[WARNING] GOOGLE_API_KEY or GEMINI_API_KEY environment variables not detected.")
        print("Please define one of them before running the script.")

    try:
        if os.path.exists(CSV_PATH) and os.path.getsize(CSV_PATH) > 0:
            ingest_data()
        
        print("Building agent workflow...")
        agent = build_agent()
        
        test_state = {
            "question": "What content is in the data?",
            "documents": [],
            "generation": ""
        }
        
        print("Invoking agent workflow...")
        result = agent.invoke(test_state)
        print("\n=== Agent Result ===")
        print("Generation:", result["generation"])
        
    except Exception as e:
        print(f"[ERROR] An error occurred: {e}")