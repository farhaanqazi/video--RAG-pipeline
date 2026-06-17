import os
import json
from openai import OpenAI

class QueryEngine:
    def __init__(self, vector_db, model_id="qwen/qwen2.5-vl-72b-instruct"):
        """
        Initialize the Query Engine using OpenRouter API.
        :param vector_db: Instance of VectorDB
        :param model_id: The text LLM to use via OpenRouter
        """
        from utils.logger import logger
        self.logger = logger
        
        self.vector_db = vector_db
        self.model_id = model_id
        
        # Load from .env natively if it exists
        if os.path.exists(".env"):
            with open(".env", "r") as f:
                for line in f:
                    if line.strip().startswith("OPENROUTER_API_KEY="):
                        key = line.split("=", 1)[1].strip().strip('"').strip("'")
                        os.environ["OPENROUTER_API_KEY"] = key

        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable is not set in .env")

        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            default_headers={
                "HTTP-Referer": "http://localhost",
                "X-Title": "Video RAG Pipeline",
            }
        )

    def answer_query(self, query):
        """
        Retrieve relevant video logs and synthesize an answer.
        """
        self.logger.info(f"Retrieving context for query: '{query}'")
        retrieved_logs = self.vector_db.search(query, top_k=3)
        
        if not retrieved_logs:
            return "I couldn't find any relevant video events to answer your question."
            
        # Build context string
        context_parts = []
        for i, log in enumerate(retrieved_logs):
            meta = log['metadata']
            desc = log['description']
            time = meta.get('timestamp', 'Unknown time')
            cam = meta.get('camera_id', 'Unknown camera')
            context_parts.append(f"[Event {i+1} | Time: {time} | Camera: {cam}]: {desc}")
            
        context_string = "\n".join(context_parts)
        
        prompt = f"""
You are an intelligent Video Surveillance Assistant.
You must answer the user's question based ONLY on the provided CCTV logs.
If the logs do not contain the answer, say "I don't know based on the video history."
Always cite the specific Event and Time in your answer.

CCTV Logs:
{context_string}

User Question: {query}
Answer:"""

        self.logger.info("Synthesizing answer using LLM...")
        try:
            chat_completion = self.client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=self.model_id,
                temperature=0.3,
            )
            return chat_completion.choices[0].message.content.strip()
        except Exception as e:
            return f"Failed to connect to OpenRouter LLM: {e}"
