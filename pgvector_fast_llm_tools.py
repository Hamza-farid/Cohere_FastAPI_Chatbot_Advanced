# ✅ Complete Fixed FastAPI + Cohere Chatbot with Weather & Structured JSON

import os
import hashlib
import psycopg2
import cohere
import json
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from contextlib import asynccontextmanager
import requests
import re

import sys
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s:%(name)s:%(message)s",
    stream=sys.stdout  # 👈 This forces logs to terminal
)
logger = logging.getLogger(__name__)

# ========== Load ENV ==========
load_dotenv()
co = cohere.Client(os.getenv("COHERE_API_KEY"))

# ========== DB Setup ==========
DB_PARAMS = {
    "dbname": "postgres",
    "user": "postgres",
    "password": os.getenv("POSTGRES_PASSWORD"),
    "host": "localhost",
    "port": 5432
}

# ========== SQL ==========
CREATE_DOCUMENTS_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    content TEXT,
    embedding VECTOR(768)
);
"""

CREATE_CHAT_HISTORY_SQL = """
CREATE TABLE IF NOT EXISTS chat_history (
    id SERIAL PRIMARY KEY,
    user_input TEXT,
    bot_response TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

INSERT_DOC_SQL = "INSERT INTO documents (content, embedding) VALUES (%s, %s);"
INSERT_CHAT_SQL = "INSERT INTO chat_history (user_input, bot_response) VALUES (%s, %s);"

SEARCH_SQL = """
SELECT content, embedding <#> (%s::vector) AS distance
FROM documents
ORDER BY distance ASC
LIMIT 1;
"""

HASH_FILE = "file_hash.txt"

# ========== Utility Functions ==========
def connect_db():
    conn = psycopg2.connect(**DB_PARAMS)
    conn.autocommit = True
    return conn

def create_tables():
    with connect_db() as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(CREATE_DOCUMENTS_SQL)
            cur.execute(CREATE_CHAT_HISTORY_SQL)

def insert_chat_history(user_input, bot_response):
    with connect_db() as conn:
        with conn.cursor() as cur:
            if isinstance(bot_response, dict):
                bot_response = json.dumps(bot_response, ensure_ascii=False)
            cur.execute(INSERT_CHAT_SQL, (user_input, bot_response))


def get_all_chat_history():
    with connect_db() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT user_input, bot_response, created_at 
                FROM chat_history 
                ORDER BY created_at DESC
                LIMIT 10;
            """)
            results = []
            for user_msg, bot_msg, time in cur.fetchall():
                # Parse bot_response if it's JSON
                try:
                    bot_msg_parsed = json.loads(bot_msg) if bot_msg.startswith('{') else {"text": bot_msg}
                except json.JSONDecodeError:
                    bot_msg_parsed = {"text": bot_msg}
                results.append((user_msg, bot_msg_parsed, time))
            return results[::-1]  # Reversing to show oldest first

def load_and_split_text(path, chunk_size=100, chunk_overlap=20):
    with open(path, "r", encoding="utf-8") as f:
        raw_text = f.read().strip()
    doc = [Document(page_content=raw_text)]
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(doc)
    return [c.page_content for c in chunks]

def embed_documents(docs):
    response = co.embed(
        texts=docs,
        model="embed-multilingual-v3.0",
        input_type="search_document"
    )
    return response.embeddings

def insert_into_pgvector(docs, vectors):
    with connect_db() as conn:
        with conn.cursor() as cur:
            for text, vec in zip(docs, vectors):
                cur.execute("SELECT 1 FROM documents WHERE content = %s", (text,))
                if cur.fetchone() is None:
                    cur.execute(INSERT_DOC_SQL, (text, vec))

def embed_query(text):
    response = co.embed(
        texts=[text],
        model="embed-multilingual-v3.0",
        input_type="search_query"
    )
    return response.embeddings[0]

def get_best_match(query_vec):
    with connect_db() as conn:
        with conn.cursor() as cur:
            cur.execute(SEARCH_SQL, (query_vec,))
            result = cur.fetchone()
            return result[0] if result else None

def get_file_hash(filepath):
    with open(filepath, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

def has_file_changed(filepath):
    current_hash = get_file_hash(filepath)
    try:
        with open(HASH_FILE, "r") as f:
            previous_hash = f.read().strip()
    except FileNotFoundError:
        previous_hash = None
    if current_hash != previous_hash:
        with open(HASH_FILE, "w") as f:
            f.write(current_hash)
        return True
    return False

def generate_response(user_input, context=None, chat_history=None):
    SYSTEM_PROMPT = """You are an expert assistant. Answer user questions in 1 to 3 sentences, maximum 3 lines. Be clear, informative, and avoid repetition. Output should be concise and complete as a single paragraph."""

    try:
        params = {
            "model": "command-r",
            "message": user_input,
            "preamble": SYSTEM_PROMPT,
            "temperature": 0.5,
            "chat_history": chat_history or []
        }

        if context:
            params["documents"] = [{"text": context}]

        response = co.chat(**params)
        answer = response.text.strip()
        return {"answer": answer}

    except Exception as e:
        return {
            "answer": f"Sorry, something went wrong: {str(e)[:100]}"
        }
    
def get_weather_by_city(city):
    api_key = os.getenv("OPENWEATHER_API_KEY")
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
    try:
        response = requests.get(url)
        if response.status_code == 200:
            data = response.json()
            logger.info(f"✅ Weather API response received for city: {city}")
            weather = data["weather"][0]["description"]
            temp_c = data["main"]["temp"]
            temp_f = temp_c * 9/5 + 32
            humidity = data["main"]["humidity"]
            wind_speed = data["wind"]["speed"]

            message = (
                f"The weather in {city} is currently '{weather}'. "
                f"Temperature: {temp_c:.1f}°C ({temp_f:.1f}°F), "
                f"Humidity: {humidity}%, Wind: {wind_speed} m/s."
            )

            return {"answer": message}
        logger.warning(f"⚠️ Weather API returned non-200 status for city '{city}': {response.status_code}")
        return {
            "answer": f"Weather data for '{city}' is unavailable. Please check the city name or try later."
        }

    except Exception as e:
        logger.error(f"❌ Error calling weather API for city '{city}': {str(e)}")
        return {
        "answer": "Weather service error occurred. Please try again later."
    }

# ========== FastAPI App ==========
@asynccontextmanager
async def lifespan(app: FastAPI):
    create_tables()
    if os.path.exists("file.txt") and has_file_changed("file.txt"):
        print("\U0001f501 Updating document embeddings...")
        docs = load_and_split_text("file.txt")
        vectors = embed_documents(docs)
        insert_into_pgvector(docs, vectors)
    yield

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class MessageRequest(BaseModel):
    message: str

@app.get("/")
def health_check():
    return {"status": "active", "endpoints": {
        "GET /messages": "Get chat history",
        "POST /messages": "Send new message"
    }}

@app.get("/messages")
def get_chat_history():
    messages = get_all_chat_history()
    return [{
        "user": user_msg,
        "bot": bot_msg,  # already parsed
        "time": str(time)
    } for user_msg, bot_msg, time in messages]

@app.post("/messages")
def handle_message(req: MessageRequest):
    logger.info(f"📥 Received user message: {req.message.strip()}")
    user_input = req.message.strip()

    # Step 1: Extract info using Cohere LLM
    extraction_prompt = f"""
    Extract this information from the message:
    - City
    - Airport (if any)
    - Date (if any)
    - Time (if any)
    - Services (like lounge, fast track)

    Respond ONLY as a JSON object, without any extra text.

    Message: "{user_input}"
    """

    try:
        extraction_response = co.chat(
            message=extraction_prompt,
            chat_history=[],
            connectors=[]
        )
        extracted = json.loads(extraction_response.text)
        city = extracted.get("City")
        logger.info(f"🌆 City extracted from prompt: {city}")

    except Exception as e:
        extracted = {"error": "Failed to extract info via LLM"}
        city = None

    # Step 2: Let LLM decide which function to call
    router_prompt = f"""
    You are a function router. Based on the following user message, decide what function to call.

    Functions:
    - get_weather
    - general_qa

    Output your answer ONLY in this JSON format: {{"function": "function_name"}}.

    Message: "{user_input}"
    """

    try:
        router_response = co.chat(
            message=router_prompt,
            chat_history=[],
            connectors=[]
        )
        logger.info(f"📨 Raw router response from LLM: {router_response.text}")
        try:
            # ✅ Clean markdown code block and parse JSON safely
            raw_text = router_response.text.strip()
            if raw_text.startswith("```"):
                raw_text = raw_text.strip("`").strip()
                if raw_text.lower().startswith("json"):
                    raw_text = raw_text[4:].strip()

            func_decision = json.loads(raw_text)
            selected_function = func_decision.get("function", "")
            logger.info(f"🔍 LLM selected function: {selected_function}")
        except Exception as e:
            logger.error(f"❌ Failed to parse router response: {e}")
            selected_function = ""

    except Exception as e:
        logger.error(f"❌ Cohere chat call failed: {e}")
        selected_function = ""

    # Step 3: Handle weather call if LLM selected it
    if selected_function == "get_weather":
        if not city:
            logger.warning(f"⚠️ get_weather selected but no city extracted from: '{user_input}'")
            return JSONResponse(content={
                "answer": "Please mention a valid city so I can check the weather."
            })

        # City is available
        weather_data = get_weather_by_city(city)
        logger.info("🌦️ Weather fetched successfully from API")

        # Let LLM decide how to respond using weather + original question
        followup_prompt = f"""
        The user asked: "{user_input}"

        The weather API responded with this:
        {weather_data["answer"]}

        Based on the API response and original message, reply to the user in a helpful, natural tone.
        """

        try:
            logger.info("🧠 Sending follow-up prompt to LLM")
            llm_final = co.chat(
                message=followup_prompt,
                chat_history=[],
                connectors=[],
                temperature=0.3
            )
            logger.info("✅ LLM responded successfully")
            llm_final_response = {"answer": llm_final.text.strip(), "extracted_info": extracted}
        except Exception as e:
            logger.error(f"❌ Error during final LLM response generation: {e}")
            llm_final_response = {
                "answer": weather_data["answer"],
                "extracted_info": extracted
            }

        insert_chat_history(user_input, llm_final_response)
        return JSONResponse(content=llm_final_response)


    # Step 4: Fallback to general RAG chatbot
    chat_history = []
    for user_msg, bot_msg, _ in get_all_chat_history():
        chat_history.extend([
            {"role": "USER", "message": user_msg},
            {"role": "CHATBOT", "message": bot_msg.get("text", str(bot_msg))}
        ])

    context = get_best_match(embed_query(user_input))
    if not context:
        fallback_response = {
            "answer": "Sorry, I couldn't find relevant information. Try rephrasing or ask something else."
        }
        insert_chat_history(user_input, fallback_response)
        return JSONResponse(content=fallback_response)

    response = generate_response(
        user_input=user_input,
        context=context,
        chat_history=chat_history
    )
    insert_chat_history(user_input, response)
    return JSONResponse(content=response)
