import os
from langchain_community.vectorstores import FAISS
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from dotenv import load_dotenv
import datetime
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()
nvidia_key = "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"
def get_text_from_file(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        text = file.read()
    return text

def get_meeting_chunks(text):
    meetings = text.split("\n\n---\n")
    return [meeting.strip() for meeting in meetings if meeting.strip()]

def get_vector_store(meeting_chunks, index_name):
    # embeddings = NVIDIAEmbeddings(
    #     model="nvidia/nemotron-3-embed-1b",
    #     api_key= nvidia_key,
    #     truncate="END"
    # )

    embeddings = HuggingFaceEmbeddings(
            model_name="intfloat/multilingual-e5-small",
            model_kwargs={"device": "cpu"},  # Change to "cuda" if you have an NVIDIA GPU
            encode_kwargs={"normalize_embeddings": True},
    )

    vector_store = FAISS.from_texts(meeting_chunks, embedding=embeddings)
    vector_store.save_local(index_name)

def create_vector_store():
    current_year = str(datetime.datetime.now().year)
    # current_year = '2023'
    if not os.path.exists("FAISS_DB"):
        os.makedirs('FAISS_DB')
    text_files = [f for f in os.listdir(f"output/{current_year}/story_files")]
    for file in text_files:
        meeting_chunks = get_meeting_chunks(get_text_from_file(f"output/{current_year}/story_files/" + file))
        index_name = f"FAISS_DB/faiss_index_{file.replace('.txt', '').replace(' ', '_')}"
        get_vector_store(meeting_chunks, index_name)