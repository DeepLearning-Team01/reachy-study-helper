import os
from langchain_core.tools import tool

from pathlib import Path
from pypdf import PdfReader

from langchain_chroma import Chroma
# from langchain_core.messages import SystemMessage, ToolMessage, HumanMessage, AIMessage

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 이건 쓰려나?
# from langchain_core.prompts import ChatPromptTemplate


WSL2_OLLAMA_MODEL_NAME = os.getenv("WSL2_OLLAMA_MODEL_NAME")
WSL2_EMBEDDING_MODEL_NAME = os.getenv("WSL2_EMBEDDING_MODEL_NAME")
WSL2_OLLAMA_BASE_URL = os.getenv("WSL2_OLLAMA_BASE_URL")


embedding_model = OllamaEmbeddings(
    model=WSL2_EMBEDDING_MODEL_NAME,
    base_url=WSL2_OLLAMA_BASE_URL,
    num_gpu=0 # GPU말고 씨퓨로 돌리게함
)

# llm_model_for_rag = ChatOllama(
#     model=WSL2_OLLAMA_MODEL_NAME,
#     base_url=WSL2_OLLAMA_BASE_URL,
#     temperature=0
# )

pdf_path = [
    r"D:\reacy_mini\aiusage_assay.pdf",
    r"D:\reacy_mini\ragtest\docs\pasta_recipe.pdf",
    r"D:\reacy_mini\ragtest\docs\pizza_recipe.pdf",
    r"D:\reacy_mini\ragtest\docs\stack_recipe.pdf"
]
raw_docs = []


for path in pdf_path:
    pdf_reader = PdfReader(path)
    file_name = Path(path).name

    for i, page in enumerate(pdf_reader.pages):
        raw_docs.append(
            Document(
                page_content=page.extract_text() or "",
                metadata={
                    "source": file_name,
                    "page": i + 1,
                },
            )
        )

# 텍스트 분할 및 Vector DB 
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

# 이게 chunked docs임
splits = text_splitter.split_documents(raw_docs)
vector_store = Chroma(
    collection_name="test_collection",
    embedding_function=embedding_model
)
vector_store.add_documents(splits)

# 검색ㄱ기 설정
retriever = vector_store.as_retriever(search_kwargs={"k": 4})

def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(doc.page_content for doc in docs)

@tool
def tool_rag(query: str) -> str:
    """사용자의 질문에 대해 Chroma Vector DB에서 검색할 때 사용합니다. 

    Args:
        query: 사용자의 질문을 Vector DB 검색에 알맞도록 수정한 문장
    """

    retrieved_docs = retriever.invoke(query)
    context_text = format_docs(retrieved_docs)

    return context_text