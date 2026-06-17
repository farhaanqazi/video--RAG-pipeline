import pytest
import numpy as np
import cv2
from processing.ocr_engine import OCREngine

def test_ocr_engine_initialization():
    # Force CPU to avoid GPU issues in CI/Test environments
    engine = OCREngine(use_gpu=False)
    assert engine.reader is not None

def test_extract_text_empty_frame():
    engine = OCREngine(use_gpu=False)
    # Blank black image
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    text = engine.extract_text(frame)
    assert text == []

def test_extract_text_with_text():
    engine = OCREngine(use_gpu=False)
    
    # Create an image with text "TEST" using OpenCV
    frame = np.zeros((100, 300, 3), dtype=np.uint8)
    cv2.putText(frame, "HELLO WORLD", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    
    # EasyOCR might not be perfectly accurate on synthetic text, but it should find something
    extracted = engine.extract_text(frame, confidence_threshold=0.1)
    
    # It should extract at least one string containing HELLO or WORLD
    found = False
    for text in extracted:
        if "HELLO" in text.upper() or "WORLD" in text.upper() or "HELO" in text.upper():
            found = True
            break
            
    assert found
