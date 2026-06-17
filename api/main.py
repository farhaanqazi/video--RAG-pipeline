from fastapi import FastAPI, Depends, HTTPException
from sqlalchemy.orm import Session
from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime

from storage.database import get_db, Base, engine
from storage.vector_db import VectorDB
from retrieval.query_engine import QueryEngine
from utils.logger import logger

app = FastAPI(title="AI Video Intelligence Platform API")

# Ensure tables are created
Base.metadata.create_all(bind=engine)

# In-memory instances for the POC
vector_db = VectorDB()
query_engine = QueryEngine(vector_db=vector_db)

class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str

@app.get("/")
def read_root():
    return {"status": "ok", "message": "Video RAG API is running."}

@app.post("/api/query", response_model=QueryResponse)
def query_video_history(request: QueryRequest):
    """
    Search the video history using natural language.
    """
    logger.info(f"API received query: {request.question}")
    try:
        answer = query_engine.answer_query(request.question)
        return {"answer": answer}
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/health")
def health_check():
    return {"status": "healthy"}
