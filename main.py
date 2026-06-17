import argparse
import os
import time

# GLOBAL FIX for Windows Python httpx bug
if "SSL_CERT_FILE" in os.environ and not os.path.exists(os.environ["SSL_CERT_FILE"]):
    del os.environ["SSL_CERT_FILE"]

from ingestion.event_filter import EventFilter
from processing.vlm_processor import VLMProcessor
from storage.vector_db import VectorDB
from utils.logger import logger

def ingest_video(source, camera_id):
    """
    Run the ingestion pipeline on a video source.
    """
    logger.info(f"--- Starting Video Ingestion for Source: {source} ---")
    
    # 1. Initialize Event Filter
    # In a real setup, output_dir should be managed
    output_dir = "data/chunks"
    filter = EventFilter(output_dir=output_dir)
    
    # 2. Extract Chunks
    logger.info("Running event filter...")
    chunk_paths = filter.process_stream(source)
    logger.info(f"Extracted {len(chunk_paths)} chunks containing events.")
    
    if not chunk_paths:
        logger.info("No events detected. Exiting ingestion.")
        return

    # 3. Initialize VLM
    # Warning: Qwen2.5-VL requires significant VRAM
    try:
        vlm = VLMProcessor()
    except Exception as e:
        import traceback
        logger.error(f"Failed to load VLM. Error:\n{traceback.format_exc()}")
        return

    # 4. Initialize Vector DB
    db = VectorDB()

    # 5. Process each chunk
    for path in chunk_paths:
        logger.info(f"Processing chunk: {path}")
        
        # We need a timestamp for the metadata. For a live stream, this would be current time.
        # Here we extract it from the filename (chunk_YYYYMMDD_HHMMSS.mp4)
        filename = os.path.basename(path)
        timestamp_str = filename.replace("chunk_", "").replace(".mp4", "")
        
        # Get semantic description from VLM
        log_data = vlm.process_video_chunk(path)
        logger.info(f"Generated Log: {log_data.get('description', 'No description')}")
        
        # Store in Vector DB
        db.upsert_log(path, camera_id, timestamp_str, log_data)
        
    logger.info("--- Ingestion Complete ---")


def query_system(initial_question=None):
    """
    Interactive loop for querying the system, or one-shot if initial_question is provided.
    """
    logger.info("--- Video RAG Query Interface ---")
    
    db = VectorDB()
    engine = QueryEngine(vector_db=db)
    
    if initial_question:
        answer = engine.answer_query(initial_question)
        print("\n" + "="*50)
        print("ANSWER:")
        print(answer)
        print("="*50)
        return
        
    while True:
        try:
            user_input = input("\nAsk a question about the video history (or 'quit' to exit): ")
            if user_input.lower() in ['quit', 'exit', 'q']:
                break
                
            if not user_input.strip():
                continue
                
            answer = engine.answer_query(user_input)
            print("\n" + "="*50)
            print("ANSWER:")
            print(answer)
            print("="*50)
            
        except KeyboardInterrupt:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Video RAG Pipeline")
    parser.add_argument("mode", choices=["ingest", "query"], help="Mode to run the pipeline in")
    parser.add_argument("--source", type=str, help="Video source (path or RTSP) for ingest mode")
    parser.add_argument("--camera-id", type=str, default="cam_01", help="Camera ID for ingest mode")
    parser.add_argument("--question", type=str, help="Specific question to ask in query mode (one-shot)")
    
    args = parser.parse_args()
    
    if args.mode == "ingest":
        if not args.source:
            print("Error: --source is required for ingest mode")
            exit(1)
        ingest_video(args.source, args.camera_id)
    elif args.mode == "query":
        query_system(initial_question=args.question)
