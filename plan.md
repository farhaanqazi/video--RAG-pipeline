# Architecture Upgrade Plan: Enterprise AI Video Intelligence Platform

This document outlines the technical gap analysis between the current `Video RAG pipeline` project and the provided SRS architecture document, followed by a phased implementation plan to bring the codebase up to enterprise standards.

## 1. Technical Gap Analysis

The current codebase is a functional, entry-level proof-of-concept for Video RAG, operating primarily as a CLI tool. It implements the core idea of chunking video and embedding VLM descriptions, but lacks the sophisticated preprocessing, tracking, relational structuring, and presentation layers detailed in the SRS.

| Architecture Component | Target State (from PDF) | Current Project Status | Gap / Required Work |
| :--- | :--- | :--- | :--- |
| **Ingestion & Frame Extraction** | (Stages 1-2) OpenCV, MP4/RTSP handling | Basic OpenCV capture (`stream_capture.py`) | Expand to robustly handle batch files and resilient RTSP streams. |
| **Dynamic FPS Engine** | (Stage 3) State machine (IDLE 0.1 to BURST 5 FPS) based on Activity Score | Simple static frame skipping (`frame_skip=5`) | Implement state machine and Activity Density Score (ADS) logic. |
| **Event Candidate Layer** | (Stage 4) Visual Novelty Score using SSIM, Motion, Histogram | YOLO confidence threshold only | Build SSIM, Histogram, and Motion delta calculators for frame de-duplication. |
| **Object Tracking** | YOLO + ByteTrack for persistent Track IDs and Object Memory | YOLOv10n bounding boxes only, no cross-frame tracking | Integrate `ByteTrack` algorithm to associate detections across frames. |
| **Vision Model (VLM)** | (Stage 5) Qwen 2.5 VL | Implemented (`vlm_processor.py`) | Already using Qwen 2.5 VL via OpenRouter. |
| **OCR Processing** | (Stage 6) Extract structural text from frames | **Missing** | Integrate EasyOCR or Tesseract for text extraction. |
| **Behavior Analytics** | Detect Loitering, Fight, Abandoned Object | **Missing** | Build trajectory analysis over ByteTrack memory. |
| **Incident Engine** | (Stages 7-8) Aggregate events, correlate into incidents via Similarity Engine | **Missing** | Build correlation logic combining visual, temporal, and narrative similarity. |
| **Narrative Builder** | (Stage 9) Gemini for readable incident summaries | Basic LLM query at retrieval time only | Implement proactive incident summarization pipeline using Gemini. |
| **Media Assets** | (Stage 10) Poster Generator (PNG/JPEG) | **Missing** | Implement frame sharpness scoring to select/save thumbnails. |
| **Vector DB** | (Stages 11-12) BGE-M3 Embeddings + Qdrant | BGE-M3 + ChromaDB | Migrate from ChromaDB to Qdrant. |
| **Relational DB** | PostgreSQL for structured metadata (Videos, Frames, Alerts) | **Missing** | Introduce PostgreSQL and SQLAlchemy ORM. |
| **Presentation** | (Stage 14) React Dashboard + FastAPI | CLI only (`main.py`) | Develop FastAPI backend and React frontend. |

---

## 2. Proposed Implementation Plan

To systematically upgrade the system, we will follow a 4-phase rollout.

### Phase 1: Advanced Ingestion & Intelligent Filtering (Stages 1-4 & Tracking)
Focus: Optimize upstream processing before hitting the expensive VLM.
*   **Implement Dynamic FPS Engine:** Replace static frame skipping with the state machine (IDLE, LOW, NORMAL, HIGH, BURST) based on YOLO activity levels.
*   **Implement Event Candidate Layer:** Add OpenCV-based SSIM and Histogram comparison to drop redundant frames (Visual Novelty Score).
*   **Integrate ByteTrack:** Upgrade `event_filter.py` to utilize ByteTrack alongside YOLO to assign persistent IDs to objects across frames.

### Phase 2: Data Persistence & Extraction Upgrades (Stages 6, 12 & PostgreSQL)
Focus: Move from a purely unstructured vector approach to a structured, relational enterprise schema.
*   **PostgreSQL Setup:** Scaffold the relational database using SQLAlchemy. Define schemas for `Videos`, `Frames`, `Events`, `Incidents`, and `Users`.
*   **Migrate Vector DB:** Swap `ChromaDB` for `Qdrant` to match the target architecture.
*   **OCR Integration:** Add an OCR execution block (Stage 6) alongside the VLM to extract textual data from candidate frames and store it in PostgreSQL.

### Phase 3: Analytics & Correlation Engine (Stages 7-9 & Behavior)
Focus: Generate higher-order intelligence from raw events.
*   **Behavior Analytics Module:** Build logic to analyze object trajectories (from ByteTrack) to flag specific behaviors (e.g., Loitering, Intrusion).
*   **Event & Incident Correlation:** Build the "Similarity Engine" to group related events into Incidents based on temporal decay, participants, and scene.
*   **Gemini Narrative Builder:** Integrate the Gemini API to automatically summarize correlated incident chains into readable text.

### Phase 4: API & Presentation Layer (Stages 10, 13, 14)
Focus: Expose the system to human operators.
*   **Poster Generator:** Implement the sharpness/quality ranking to automatically save incident thumbnails.
*   **FastAPI Backend:** Wrap the pipeline and query engine in a REST/WebSocket API.
*   **React Dashboard:** Build the timeline view, event gallery, and incident explorer UI.
