import os
import time
import logging
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_community.chat_models import ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
)
logger = logging.getLogger("analysis")

load_dotenv()


# Build FAISS retriever from raw text
def build_retriever_from_text(file_path: str, text: str, chunk_size: int = 800, overlap: int = 100, k: int = 3):
    start_time = time.time()
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    chunks = splitter.split_text(text)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    vs = FAISS.from_texts(chunks, embeddings)
    logger.info(f"[{file_path}] FAISS vector store built successfully in {time.time() - start_time:.2f}s")

    return vs.as_retriever(search_kwargs={"k": k})


# Together.ai LLM (LLaMA) factory
def together_llm(model: str = "meta-llama/Llama-Vision-Free", temperature: float = 0.2, max_tokens: int = 512):
    logger.info(f"Initializing LLM: {model} (temp={temperature}, max_tokens={max_tokens})")
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        openai_api_key=os.getenv("TOGETHER_API_KEY"),
        openai_api_base="https://api.together.xyz/v1"
    )


# Q&A over PDF (RAG)
def rag_qa(file_path: str, text: str, question: str, model: str = "meta-llama/Llama-Vision-Free"):
    logger.info(f"[{file_path}] Starting RetrievalQA for question: '{question}'")
    try:
        retriever = build_retriever_from_text(file_path, text)
        llm = together_llm(model=model)

        start_time = time.time()
        qa = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever,
            return_source_documents=True,
            chain_type="stuff"
        )

        result = qa({"query": question})
        elapsed = time.time() - start_time

        logger.info(f"[{file_path}] QA completed in {elapsed:.2f}s")
        return result["result"], result.get("source_documents", [])
    except Exception as e:
        logger.error(f"[{file_path}] QA failed: {e}")
        return None, []


# Summarize PDF text
def summarize_text(file_path: str, text: str, model: str = "meta-llama/Llama-Vision-Free"):
    try:
        prompt = (
            "You are a concise technical summarizer. Summarize the following document in 6-10 bullet points, "
            "preserving key facts, numbers, and definitions. Text:\n\n"
            f"{text}"
        )
        llm = together_llm(model=model, temperature=0.2, max_tokens=400)

        start_time = time.time()
        output = llm.invoke(prompt)
        elapsed = time.time() - start_time

        logger.info(f"[{file_path}] Summarization completed in {elapsed:.2f}s")
        return output.content.strip()
    except Exception as e:
        logger.error(f"[{file_path}] Summarization failed: {e}")
        return None