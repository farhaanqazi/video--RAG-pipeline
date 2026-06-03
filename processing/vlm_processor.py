import os
import json
import base64
import cv2
from openai import OpenAI

class VLMProcessor:
    def __init__(self, model_id="qwen/qwen2.5-vl-72b-instruct"):
        """
        Initialize the VLM Processor using OpenRouter API.
        :param model_id: OpenRouter vision model ID.
        """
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
            raise ValueError("OPENROUTER_API_KEY environment variable is not set. Please set it to use OpenRouter.")
            
        print(f"Initializing OpenRouter Client for model {self.model_id}...")
        
        # httpx (used by OpenAI client) crashes if SSL_CERT_FILE points to a missing file.
        if "SSL_CERT_FILE" in os.environ and not os.path.exists(os.environ["SSL_CERT_FILE"]):
            print("Warning: SSL_CERT_FILE points to a missing file. Removing it from environment to avoid errors.")
            del os.environ["SSL_CERT_FILE"]
        
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            default_headers={
                "HTTP-Referer": "http://localhost", # Optional, for including your app on openrouter.ai rankings.
                "X-Title": "Video RAG Pipeline", # Optional. Shows in rankings on openrouter.ai.
            }
        )
        
        self.system_prompt = """
        You are a highly observant security and event analysis AI.
        Analyze the provided frames from a video carefully. Describe all subjects, their clothing colors, objects present, and specific actions happening.
        Your output MUST be exactly in valid JSON format as follows, without any markdown formatting or extra text:
        {
            "description": "Detailed string describing what happens in the video.",
            "subjects": ["subject 1", "subject 2"],
            "actions": ["action 1", "action 2"]
        }
        """

    def _extract_frames_base64(self, video_path, num_frames=3):
        """
        Extract frames from video and convert to base64.
        """
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        frames_base64 = []
        if total_frames > 0:
            step = max(1, total_frames // num_frames)
            for i in range(num_frames):
                frame_idx = i * step
                if frame_idx >= total_frames:
                    frame_idx = total_frames - 1
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if ret:
                    # resize to save tokens/bandwidth
                    frame = cv2.resize(frame, (640, 480))
                    _, buffer = cv2.imencode('.jpg', frame)
                    b64_str = base64.b64encode(buffer).decode('utf-8')
                    frames_base64.append(f"data:image/jpeg;base64,{b64_str}")
        cap.release()
        return frames_base64

    def process_video_chunk(self, video_path):
        """
        Process a video chunk and return the JSON log.
        """
        print(f"Extracting frames from {video_path} for OpenRouter API...")
        base64_frames = self._extract_frames_base64(video_path, num_frames=3)
        
        if not base64_frames:
            return {"description": "Error: Could not extract frames from video.", "subjects": [], "actions": []}
        
        content = [{"type": "text", "text": "Describe this video clip (represented by these sequential frames) in JSON format."}]
        for b64 in base64_frames:
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": b64
                }
            })
            
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": content}
        ]

        print(f"Calling OpenRouter API ({self.model_id})...")
        try:
            chat_completion = self.client.chat.completions.create(
                messages=messages,
                model=self.model_id,
                temperature=0.1,
                max_tokens=256,
            )
            
            output_text = chat_completion.choices[0].message.content
            
            clean_text = output_text.strip()
            if clean_text.startswith("```json"):
                clean_text = clean_text[7:]
            if clean_text.endswith("```"):
                clean_text = clean_text[:-3]
                
            return json.loads(clean_text)
            
        except Exception as e:
            print(f"Failed to generate/parse JSON from OpenRouter. Error: {e}")
            return {
                "description": "Error during API call or JSON parsing.",
                "subjects": [],
                "actions": []
            }
