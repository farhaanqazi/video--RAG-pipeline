import json
import urllib.request
import urllib.parse

class QueryEngine:
    def __init__(self, vector_db, llm_model="llama3", ollama_url="http://localhost:11434/api/generate"):
        """
        Initialize the Query Engine.
        :param vector_db: Instance of VectorDB
        :param llm_model: The LLM to use via Ollama (e.g., 'llama3')
        """
        self.vector_db = vector_db
        self.llm_model = llm_model
        self.ollama_url = ollama_url

    def answer_query(self, query):
        """
        Retrieve relevant video logs and synthesize an answer.
        """
        print(f"Retrieving context for query: '{query}'")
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

        print("Synthesizing answer using LLM...")
        return self._call_ollama(prompt)
        
    def _call_ollama(self, prompt):
        data = {
            "model": self.llm_model,
            "prompt": prompt,
            "stream": False
        }
        
        req = urllib.request.Request(
            self.ollama_url, 
            data=json.dumps(data).encode('utf-8'),
            headers={'Content-Type': 'application/json'}
        )
        
        try:
            with urllib.request.urlopen(req) as response:
                result = json.loads(response.read().decode('utf-8'))
                return result.get("response", "Error generating response.")
        except Exception as e:
            return f"Failed to connect to local LLM: {e}"
