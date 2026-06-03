import chromadb
from sentence_transformers import SentenceTransformer
import uuid

class VectorDB:
    def __init__(self, persist_directory="./chroma_db", collection_name="video_events"):
        """
        Initialize ChromaDB and the Embedding Model.
        """
        print(f"Initializing Vector DB at {persist_directory}...")
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        # Load embedding model. BAAI/bge-m3 is state-of-the-art for semantic search
        print("Loading embedding model BAAI/bge-m3...")
        self.embedding_model = SentenceTransformer('BAAI/bge-m3')
        
        # Create or get the collection
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def upsert_log(self, video_path, camera_id, timestamp, log_data):
        """
        Convert text description to vector and store it in DB.
        :param video_path: Path to the original video chunk.
        :param camera_id: Identifier of the camera.
        :param timestamp: When the event occurred.
        :param log_data: The JSON dictionary from the VLM.
        """
        # We index the main description, but we could also concatenate subjects and actions
        text_to_embed = log_data.get("description", "")
        if not text_to_embed:
            return
            
        vector = self.embedding_model.encode([text_to_embed])[0]
        
        # We need a unique ID for each log
        doc_id = str(uuid.uuid4())
        
        metadata = {
            "video_path": video_path,
            "camera_id": camera_id,
            "timestamp": timestamp,
            "subjects": ", ".join(log_data.get("subjects", [])),
            "actions": ", ".join(log_data.get("actions", []))
        }
        
        self.collection.add(
            ids=[doc_id],
            embeddings=[vector.tolist()],
            metadatas=[metadata],
            documents=[text_to_embed]
        )
        print(f"Upserted vector for {video_path} into DB.")

    def search(self, query, top_k=3):
        """
        Search the DB for the most relevant video logs.
        :param query: User's natural language question.
        :param top_k: Number of results to return.
        """
        query_vector = self.embedding_model.encode([query])[0]
        
        results = self.collection.query(
            query_embeddings=[query_vector.tolist()],
            n_results=top_k
        )
        
        retrieved_logs = []
        if results['documents'] and len(results['documents']) > 0:
            docs = results['documents'][0]
            metas = results['metadatas'][0]
            
            for i in range(len(docs)):
                retrieved_logs.append({
                    "description": docs[i],
                    "metadata": metas[i]
                })
                
        return retrieved_logs
