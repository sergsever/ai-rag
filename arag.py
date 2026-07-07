#https://habr.com/ru/companies/otus/articles/979458/
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
#from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.documents import Document
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

print('start')
os.environ["OPENAI_API_BASE_URL"] = "http://localhost:11434/v1"
os.environ["OPENAI_API_KEY"] = "ollama"
os.environ["OPENAI_MODEL_NAME"] = "yandex/YandexGPT-5-Lite-8B-instruct-GGUF:latest"
FILE_PATH = "data/wonderland.txt"

text = open(FILE_PATH, encoding="utf-8").read()

print('text: ', text[:40])

chunk_size = 1000
chunk_overlap=200
#split
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap,
    length_function=len,
    separators=["\n\n", "\n", ". ", " ", ""]
)
text_chunks = text_splitter.split_text(text)
print(f" Created {len(text_chunks)} chunks")
# to docs
documents = []
for i, chunk in enumerate(text_chunks):
	doc = Document(
        page_content=chunk,
        metadata={
            "chunk_id": i,
            "chunk_length": len(chunk),
            "source": "ече_document"
        }
    )
	documents.append(doc)
print(f" Created {len(documents)} document objects")
# vector db
print('embeddings model')
# embeddings_model = OpenAIEmbeddings(
#     model="text-embedding-3-small"  # OpenAI's latest embedding model
# )
embeddings = OllamaEmbeddings(
    model="nomic-embed-text", 
    base_url="http://localhost:11434"
)
print('embeddings model created')
vector_store = FAISS.from_documents(
    documents=documents,
    embedding=embeddings
)
print('vector db created')
#prompt
system_prompt = """
You are a helpful AI assistant that answers questions based on the provided context.

Rules:

1. Only use information from the provided context to answer questions
2. If the context doesn't contain enough information, say so honestly
3. Be specific and cite relevant parts of the context
4. Keep your answers clear and concise
5. If you're unsure, admit it rather than guessing

Context:
{context}

Question: {input}

Answer based on the context above:

"""
prompt_template = ChatPromptTemplate.from_template(system_prompt)

print(" Prompt template created!")
retriever = vector_store.as_retriever(
    search_kwargs={"k": 4}  # Retrieve top 4 most relevant chunks
)
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

llm = ChatOpenAI(
     model="yandex/YandexGPT-5-Lite-8B-instruct-GGUF:latest",
    base_url='http://localhost:11434/v1/',
    api_key='ollama',  # required but ignored
)
rag_chain = (
    {
        "context": retriever | format_docs,  # Retrieve docs and format them
        "input": RunnablePassthrough()       # Pass the question through
    }
    | prompt_template                        # Format the prompt with context and question
    | llm                                   # Send to language model
    | StrOutputParser()                     # Parse the output to a string
)

print(" Complete RAG system ready!")
#ask questions
def ask_document_question(question: str):
    print(f" Question: {question}")
    print(" Thinking...")

    # Get the answer from our RAG system
    # With LCEL, we pass the question directly as a string
    response = rag_chain.invoke(question)

    # Display the answer
    print(f"\n Answer:")
    print(f"{response}")
    
ask_document_question('What Alice said?')
