import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

load_dotenv()

OLLAMA_BASE_URL = os.getenv("WSL2_OLLAMA_BASE_URL") or "http://127.0.0.1:11434"
EMBEDDING_MODEL_NAME = os.getenv("WSL2_EMBEDDING_MODEL_NAME") or "bge-m3"

ROOT_DIR = Path(__file__).resolve().parents[2]
DOCS_DIR = ROOT_DIR / "docs"  # 강의자료 PDF가 들어 있는 폴더
DB_DIR = ROOT_DIR / "rag_db"  # 만들어 둔 Vector DB를 저장하는 폴더
PDF_NAMES = ["chap08_dnn.pdf", "chap10_cnn.pdf", "chap12_nlp1.pdf", "chap17_rag.pdf"]

_retriever = None  # 한 번 만든 검색기를 보관함


# docs 폴더의 PDF를 읽어 쪽마다 Document로 만듦 (글자가 없는 쪽은 건너뜀)
def load_pdf_pages() -> list[Document]:
    pages = []
    for name in PDF_NAMES:
        path = DOCS_DIR / name
        if not path.exists():
            print(f"(강의자료 없음: {path})")
            continue
        reader = PdfReader(str(path))
        for i, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(Document(page_content=text, metadata={"source": name, "page": i + 1}))
    return pages


# 저장해 둔 Vector DB가 있으면 불러오고, 없으면 PDF를 읽어 만들어 저장한 뒤 검색기를 돌려줌
def build_index():
    global _retriever
    if _retriever is not None:
        return _retriever

    embedding_model = OllamaEmbeddings(
        model=EMBEDDING_MODEL_NAME,
        base_url=OLLAMA_BASE_URL,
        num_gpu=0,  # GPU 없이 CPU로 실행함
    )
    vector_store = Chroma(
        collection_name="lecture_notes",
        embedding_function=embedding_model,
        persist_directory=str(DB_DIR),
    )

    if vector_store.get(limit=1)["ids"]:
        print("(저장된 강의자료를 불러왔습니다.)")
    else:
        pages = load_pdf_pages()
        if not pages:
            raise RuntimeError(f"강의자료 PDF를 찾지 못했습니다. {DOCS_DIR} 폴더를 확인해 주세요.")
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        splits = splitter.split_documents(pages)
        batch = 32
        for start in range(0, len(splits), batch):
            vector_store.add_documents(splits[start:start + batch])
            print(f"(강의자료 준비 중: {min(start + batch, len(splits))}/{len(splits)})")

    _retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    _retriever.invoke("워밍업")  # 임베딩 모델을 미리 메모리에 올려 첫 검색이 느리지 않게 함
    return _retriever


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(f"[{doc.metadata['source']} {doc.metadata['page']}쪽]\n{doc.page_content}" for doc in docs)


# 질문과 가까운 강의자료 내용을 찾아 글자로 돌려줌
def search_lectures(query: str) -> str:
    retriever = build_index()
    return format_docs(retriever.invoke(query))


@tool
def tool_rag(query: str) -> str:
    """사용자의 질문에 대해 Chroma Vector DB에서 검색할 때 사용합니다.

    Args:
        query: 사용자의 질문을 Vector DB 검색에 알맞도록 수정한 문장
    """
    return search_lectures(query)


# [단독 실행 테스트] 이 파일만 실행할 때 동작 확인
if __name__ == "__main__":
    import time

    start = time.time()
    build_index()
    print(f"준비 시간: {time.time() - start:.1f}초")
    print(search_lectures("합성곱 신경망에서 풀링은 무엇인가요?"))