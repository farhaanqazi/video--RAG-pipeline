import os
from openai import OpenAI
from utils.logger import logger
import datetime

class IncidentEngine:
    def __init__(self, gemini_model_id="google/gemini-pro"):
        """
        Engine for grouping events into Incidents and generating narratives.
        Using OpenRouter to access Gemini Pro for the narrative generation.
        """
        self.model_id = gemini_model_id
        
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            logger.warning("OPENROUTER_API_KEY not found. Incident narratives will not be generated.")
            self.client = None
        else:
            self.client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=api_key,
                default_headers={
                    "HTTP-Referer": "http://localhost",
                    "X-Title": "Video RAG Pipeline",
                }
            )

    def correlate_events(self, events, time_window_seconds=300):
        """
        Similarity Engine: Group events into incidents based on temporal proximity.
        Advanced implementations would use Vector Similarity (Scene, Participant, Narrative).
        Here we do a basic temporal correlation for demonstration.
        
        :param events: List of dictionaries describing events.
        """
        if not events:
            return []
            
        # Sort events by timestamp
        # Assuming events have 'timestamp' as a datetime object
        events.sort(key=lambda x: x.get('timestamp', datetime.datetime.min))
        
        incidents = []
        current_incident = [events[0]]
        
        for i in range(1, len(events)):
            prev_event = events[i-1]
            curr_event = events[i]
            
            time_diff = (curr_event['timestamp'] - prev_event['timestamp']).total_seconds()
            
            # If within the temporal window, group them
            if time_diff <= time_window_seconds:
                current_incident.append(curr_event)
            else:
                incidents.append(current_incident)
                current_incident = [curr_event]
                
        incidents.append(current_incident)
        logger.info(f"Correlated {len(events)} events into {len(incidents)} incidents.")
        return incidents

    def generate_narrative(self, incident_events):
        """
        Gemini Narrative Builder: Pass the correlated events to Gemini to write an operational report.
        """
        if not self.client:
            return "Narrative generation unavailable (Missing API Key)."
            
        if not incident_events:
            return "No events to summarize."
            
        context_parts = []
        for i, ev in enumerate(incident_events):
            time_str = ev.get('timestamp').strftime("%H:%M:%S") if ev.get('timestamp') else "Unknown"
            desc = ev.get('description', 'No description')
            behaviors = ev.get('behaviors', [])
            beh_str = f" [Behaviors Detected: {', '.join(behaviors)}]" if behaviors else ""
            context_parts.append(f"Event {i+1} at {time_str}: {desc}{beh_str}")
            
        context_string = "\n".join(context_parts)
        
        prompt = f"""
You are an expert Security Operations Center (SOC) analyst.
Review the following sequence of CCTV events which have been correlated into a single incident.
Write a clear, concise, investigator-readable narrative summarizing what occurred.
Focus on who did what, the timeline, and any suspicious behaviors.

Events:
{context_string}

Incident Narrative Report:"""

        logger.info("Generating Incident Narrative via Gemini...")
        try:
            chat_completion = self.client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=self.model_id,
                temperature=0.2,
            )
            narrative = chat_completion.choices[0].message.content.strip()
            logger.info("Narrative generated successfully.")
            return narrative
        except Exception as e:
            logger.error(f"Failed to generate narrative: {e}")
            return f"Error generating narrative: {e}"
