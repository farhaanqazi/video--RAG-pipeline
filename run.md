# How to Run the Video RAG Pipeline (Micro Baby Steps)

Welcome! This guide will walk you through exactly how to get the entire Enterprise Video RAG Pipeline running on your local machine, step-by-step.

---

## Part 1: Initial Setup (Do this once)

### Step 1: Open a Terminal
1. Open your code editor (like VS Code).
2. Open a new terminal window inside the `F:\Video RAG pipeline` folder.

### Step 2: Install Python Dependencies
You need to install all the required Python packages for the AI models, databases, and API.
1. In the terminal, type the following command and press Enter:
   ```bash
   pip install -r requirements.txt
   ```
2. Wait for all the packages to finish downloading and installing. This might take a few minutes.

### Step 3: Set up your API Key
The system uses OpenRouter for the Vision Language Model (Qwen) and Narrative generation (Gemini).
1. Look for a file named `.env` in the `F:\Video RAG pipeline` folder.
2. Open it and ensure it has your API key inside. It should look exactly like this:
   ```env
   OPENROUTER_API_KEY="your-actual-api-key-here"
   ```
   *(If you don't have a `.env` file, create a new file, name it `.env`, and paste that line inside with your key).*

---

## Part 2: Running the Tests (Optional but Recommended)

Before starting the app, let's make sure everything we built works properly.

1. In your terminal, run the smoke tests by typing:
   ```bash
   pytest tests/smoke_test.py -v
   ```
2. You should see green `PASSED` text for the Database, Qdrant, OCR, and Ingestion smoke tests.
3. If you want to run *all* tests, just type:
   ```bash
   pytest -v
   ```

---

## Part 3: Running the Backend API Server

The backend runs on FastAPI and handles all the heavy lifting (database queries, running models).

1. In your terminal, type this command and press Enter:
   ```bash
   uvicorn api.main:app --reload
   ```
2. You should see text that says something like `Application startup complete` and `Uvicorn running on http://127.0.0.1:8000`.
3. **Success!** Your backend is now running.
4. Keep this terminal window open. Do not close it!

*(Optional Check: Open your web browser and go to `http://127.0.0.1:8000/docs`. You will see a beautiful interface showing your API endpoints.)*

---

## Part 4: Running the Frontend React Dashboard

Now we need to start the user interface. We need a **second** terminal for this.

1. In VS Code, click the `+` button in the terminal panel to open a **new** terminal. 
2. In this new terminal, you need to go into the dashboard folder. Type:
   ```bash
   cd dashboard
   ```
3. First, install the Node.js packages required for the React app. Type:
   ```bash
   npm install
   ```
   *(Wait for this to finish).*
4. Now, start the React development server by typing:
   ```bash
   npm run dev
   ```
5. You will see a message in the terminal saying the app is running (usually at `http://localhost:5173`).
6. Hold the `Ctrl` key on your keyboard and click that `http://localhost:5173` link in the terminal to open the dashboard in your web browser.

---

## Part 5: Running the Ingestion Pipeline (Processing a Video)

The API and Dashboard are running, but right now your database is empty! You need to feed a video into the pipeline so it can extract events and analyze them.

1. Open a **third** terminal window in VS Code.
2. Make sure you are in the main folder (`F:\Video RAG pipeline`). If not, navigate there.
3. Put an MP4 video file you want to test somewhere on your computer (e.g., `F:\Video RAG pipeline\raw-video\test_video.mp4`).
4. Run the ingestion command by typing:
   ```bash
   python main.py ingest --source "raw-video/test_video.mp4" --camera-id "cam_01"
   ```
5. You will see logs appearing in your terminal (and in `logs/app.log`) as the system dynamically scans the video, detects activity, extracts frames, creates chunks, and generates the AI logs!
6. Once it says `--- Ingestion Complete ---`, you can go to your React Dashboard or the API Docs to search through the events!

---

### How to shut everything down:
When you are completely finished working:
1. Go to the terminal running the API (Part 3) and press `Ctrl + C`.
2. Go to the terminal running the React Dashboard (Part 4) and press `Ctrl + C`.
