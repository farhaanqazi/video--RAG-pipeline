import os
from qdrant_client import QdrantClient
from qdrant_client.http import models
from sentence_transformers import SentenceTransformer
import uuid

class VectorDB:
    def __init__(self, collection_name="video_events"):
        """
        Initialize Qdrant Vector Database and Embedding Model.
        """
        from utils.logger import logger
        self.logger = logger
        
        self.logger.info("Initializing Qdrant Vector DB...")
        # For simplicity, using local in-memory/file storage. Can connect to remote Qdrant easily.
        qdrant_url = os.environ.get("QDRANT_URL", None)
        if qdrant_url:
            self.client = QdrantClient(url=qdrant_url)
        else:
            self.client = QdrantClient(path="./qdrant_db")
            
        self.collection_name = collection_name
        
        self.logger.info("Loading embedding model BAAI/bge-m3...")
        self.embedding_model = SentenceTransformer('BAAI/bge-m3')
        
        # BAAI/bge-m3 outputs vector of size 1024
        vector_size = self.embedding_model.get_sentence_embedding_dimension()
        
        # Create collection if it doesn't exist
        if not self.client.collection_exists(collection_name=self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
            )

    def upsert_log(self, video_path, camera_id, timestamp, log_data):
        """
        Convert text description to vector and store it in Qdrant DB.
        """
        text_to_embed = log_data.get("description", "")
        if not text_to_embed:
            return
            
        vector = self.embedding_model.encode([text_to_embed])[0]
        doc_id = str(uuid.uuid4())
        
        payload = {
            "video_path": video_path,
            "camera_id": camera_id,
            "timestamp": timestamp,
            "subjects": ", ".join(log_data.get("subjects", [])),
            "actions": ", ".join(log_data.get("actions", [])),
            "description": text_to_embed
        }
        
        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                models.PointStruct(
                    id=doc_id,
                    vector=vector.tolist(),
                    payload=payload
                )
            ]
        )
        self.logger.info(f"Upserted vector for {video_path} into Qdrant DB.")

    def search(self, query, top_k=3):
        """
        Search Qdrant for the most relevant video logs.
        """
        query_vector = self.embedding_model.encode([query])[0]
        
        search_result = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector.tolist(),
            limit=top_k
        )
        
        retrieved_logs = []
        for hit in search_result:
            retrieved_logs.append({
                "description": hit.payload.get("description", ""),
                "metadata": hit.payload
            })
            
        return retrieved_logs
