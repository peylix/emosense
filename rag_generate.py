import datetime
import os
import json
import time
from PyPDF2 import PdfReader
from dotenv import load_dotenv
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.retrieval_qa.base import RetrievalQA
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

load_dotenv()


def load_pdf_files(directory: str):
    """
    Load and extract text from PDF files in the given directory.
    """
    documents = []
    for filename in os.listdir(directory):
        if filename.endswith(".pdf"):
            filepath = os.path.join(directory, filename)
            try:
                reader = PdfReader(filepath)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() or ""
                documents.append(text)
            except Exception as e:
                print(f"Error reading {filename}: {e}")
    return documents


def initial_emotion_analysis(query):
    """
    Send a query directly to the LLM model for generation.
    """
    prompt = f"""

Please read the following emotion detection history and provide a summary that includes:

1. Primary Emotional States:
   - Most frequent emotions
   - Duration and intensity patterns
   - Significant emotional transitions

2. Temporal Patterns:
   - Daily/weekly cycles if present
   - Triggering patterns or sequences
   - Unusual or outlier emotional states

3. Key Statistics:
   - Distribution of different emotions
   - Average duration of emotional states
   - Frequency of emotional changes

Note that you should avoid making diagnoses or providing specific advice. If some emtions are only transient and disappear quickly, you can simply note that they may be missed detections.

Raw Emotion Detection Data:
{query}
"""
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash-8b",
        temperature=0.7,
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )
    return llm.invoke(prompt).content


def initialize_rag_system(documents_dir: str):
    # Step 1: Load documents
    docs = load_pdf_files(documents_dir)

    # Step 2: Preprocess documents
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    split_docs = text_splitter.split_documents(
        [Document(page_content=doc) for doc in docs]
    )

    # Step 3: Initialize embeddings
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004", google_api_key=os.getenv("GOOGLE_API_KEY")
    )

    # Create a FAISS vector store from the documents and their embeddings
    vector_store = FAISS.from_documents(split_docs, embeddings)

    # Step 4: Initialize LLM
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        temperature=0.6,
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )

    # Step 5: Establish RAG pipeline
    prompt_template = """
Instructions:
You are an expert mental health support AI assistant tasked with analyzing emotional patterns and providing personalized guidance. Your role is to:
1. Analyze the user's emotional history from facial recognition data
2. Cross-reference this information with mental health resources
3. Generate a comprehensive yet sensitive support response

Context Documents:
{context}

Emotional Pattern Summary:
{question}

Please provide a response that includes:
1. Pattern Analysis:
   - Identify predominant emotions and significant emotional shifts
   - Note any recurring patterns or triggers
   - Highlight unusual or concerning emotional states

2. Professional Insights:
   - Draw relevant connections to mental health literature from the provided documents
   - Explain potential implications of observed emotional patterns
   - Identify any patterns that may warrant professional attention

3. Personalized Recommendations:
   - Suggest evidence-based coping strategies
   - Provide actionable steps for emotional regulation
   - Recommend relevant self-care practices

Important Guidelines:
- Maintain a professional yet empathetic tone
- Focus on objective observations rather than diagnoses
- You can cite specific sources from provided documents when making recommendations if you think they are relevant
- Try to make the response short and concise while covering all relevant aspects
- Focus on the most significant patterns identified in the summary
- Provide practical, personalized recommendations
- Some transient emotional states may be a missed detection if they disappear quickly and contradict the overall pattern

Note: If the retrieved documents don't directly address the observed patterns, provide general evidence-based guidance while clearly indicating this limitation.
    """

    prompt = ChatPromptTemplate.from_template(prompt_template)

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(search_kwargs={"top_k": 5}),
        chain_type_kwargs={"prompt": prompt},
    )

    return qa_chain, vector_store


if __name__ == "__main__":
    print("=" * 15, "RAG Pipeline Activated", "=" * 15)

    qa_chain, vector_store = initialize_rag_system("docs")

    # get the detected emotion history from a json file
    target_file = ""
    print(f"Reading emotion history '{target_file}.json'")
    with open(f"{target_file}.json", "r") as file:
        query = json.load(file)

    # Ensure query is a string
    if isinstance(query, list):
        # convert the list of dictionaries to a string by joining the 'emotion' values
        query = " ".join(
            "[timestamp: "
            + item["timestamp"]
            + ", emotion: "
            + item["emotion"]
            + "].\n"
            for item in query
            if "emotion" in item
        )

    try:
        start_time = time.time()
        retrieved_docs = vector_store.as_retriever().invoke(query)

        initial_emotion_summarization = initial_emotion_analysis(query)
        print("Initial Emotion Summarization Completed")
        print(initial_emotion_summarization)

        answer = qa_chain.invoke(initial_emotion_summarization)
        print("Answer Generated")

        end_time = time.time()

        total_time = end_time - start_time

        print("\nGenerated Answer:\n")
        print(answer["result"])
        print("\n" + "=" * 50 + "\n")
        print(f"Inital Emotion Summarization:\n")
        print(initial_emotion_summarization)
        print("\n" + "=" * 50 + "\n")

        print(f"total time: {total_time}")

        current_time = datetime.datetime.now().strftime("%m%d%H%M%S")
        with open(
            f"output_{target_file}_{current_time}.txt", "w", encoding="utf-8"
        ) as file:
            file.write(f"User Query: {query}\n")

            file.write("\nRetrieved Documents:\n")

            for idx, doc in enumerate(retrieved_docs, 1):
                file.write(f"\nDocument {idx}:\n")
                file.write(doc.page_content)
                file.write("\n" + "-" * 40 + "\n")

            file.write("\nAnswer:\n")
            file.write(answer["result"])
            file.write("\n" + "=" * 50 + "\n")

            file.write(f"Inital Emotion Summarization:\n")
            file.write(initial_emotion_summarization)
            file.write("\n" + "=" * 50 + "\n")
    except Exception as e:
        print(f"An error occurred: {e}")
        print("\n" + "=" * 50 + "\n")
