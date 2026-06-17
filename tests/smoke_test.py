import os
import sys
import pytest

# Ensure the root directory is in the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.logger import logger
from storage.database import SessionLocal, engine, Base
from storage.vector_db import VectorDB
from processing.ocr_engine import OCREngine
from ingestion.dynamic_fps import DynamicFPSEngine
from ingestion.candidate_layer import EventCandidateLayer

def test_smoke_database():
    """Smoke test to ensure SQLAlchemy can connect and create tables."""
    logger.info("Running Database Smoke Test...")
    try:
        # Create tables in sqlite memory or test DB
        Base.metadata.create_all(bind=engine)
        db = SessionLocal()
        db.close()
        logger.info("Database Smoke Test Passed.")
    except Exception as e:
        pytest.fail(f"Database Smoke Test Failed: {e}")

def test_smoke_qdrant():
    """Smoke test to ensure Qdrant client initializes."""
    logger.info("Running Qdrant Smoke Test...")
    try:
        # Use an in-memory or ephemeral collection for test
        vdb = VectorDB(collection_name="smoke_test_collection")
        assert vdb.client is not None
        logger.info("Qdrant Smoke Test Passed.")
    except Exception as e:
        pytest.fail(f"Qdrant Smoke Test Failed: {e}")

def test_smoke_ocr():
    """Smoke test to ensure OCR engine loads."""
    logger.info("Running OCR Smoke Test...")
    try:
        # Force CPU to ensure it runs anywhere
        ocr = OCREngine(use_gpu=False)
        assert ocr is not None
        logger.info("OCR Smoke Test Passed.")
    except Exception as e:
        pytest.fail(f"OCR Smoke Test Failed: {e}")

def test_smoke_ingestion():
    """Smoke test ingestion components."""
    logger.info("Running Ingestion Smoke Test...")
    try:
        fps_engine = DynamicFPSEngine()
        candidate_layer = EventCandidateLayer()
        assert fps_engine is not None
        assert candidate_layer is not None
        logger.info("Ingestion Smoke Test Passed.")
    except Exception as e:
        pytest.fail(f"Ingestion Smoke Test Failed: {e}")
