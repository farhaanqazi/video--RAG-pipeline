import easyocr
import cv2
from utils.logger import logger

class OCREngine:
    def __init__(self, languages=['en'], use_gpu=True):
        """
        Initialize the EasyOCR reader.
        """
        logger.info(f"Initializing OCR Engine (Languages: {languages}, GPU: {use_gpu})...")
        try:
            self.reader = easyocr.Reader(languages, gpu=use_gpu)
            logger.info("OCR Engine initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize OCR Engine: {e}")
            self.reader = None

    def extract_text(self, frame, confidence_threshold=0.5):
        """
        Extract text from a video frame.
        Returns a list of extracted strings that exceed the confidence threshold.
        """
        if self.reader is None or frame is None:
            return []

        try:
            # EasyOCR expects RGB images (or paths), OpenCV uses BGR
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # detail=1 returns (bbox, text, prob)
            results = self.reader.readtext(rgb_frame, detail=1)
            
            extracted_text = []
            for (bbox, text, prob) in results:
                if prob >= confidence_threshold:
                    extracted_text.append(text)
                    
            if extracted_text:
                logger.debug(f"OCR extracted {len(extracted_text)} items.")
                
            return extracted_text
            
        except Exception as e:
            logger.error(f"Error during OCR extraction: {e}")
            return []
