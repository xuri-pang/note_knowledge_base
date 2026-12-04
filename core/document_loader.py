from pathlib import Path
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)

def load_document(file_path: str) -> list[Document]:
    p = Path(file_path)
    suffix = p.suffix.lower()
    if suffix == ".pdf":
        loader = PyPDFLoader(file_path)
    elif suffix == ".md":
        loader = TextLoader(file_path, encoding="utf-8")
    elif suffix == ".txt":
        loader = TextLoader(file_path, encoding="utf-8")
    else:
        raise Exception("仅支持 .txt .md .pdf 文件")
    docs = loader.load()
    return text_splitter.split_documents(docs)
