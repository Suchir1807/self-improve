import os
import json
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai
from google.genai import types

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class RoutineRequest(BaseModel):
    raw_routine: str

@app.get("/api/health")
def health_check():
    return {"status": "AuraOS backend online"}

@app.post("/api/parse-schedule")
async def parse_schedule(req: RoutineRequest):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500, 
            detail="GEMINI_API_KEY environment variable is not set."
        )

    client = genai.Client(api_key=api_key)

    prompt = f"""
    Analyze the following raw daily routine and convert it into a structured array of actionable schedule tasks.

    User Routine: "{req.raw_routine}"

    Requirements:
    1. Parse every explicit or implied activity into its own task entry.
    2. Assign a suitable time frame string (e.g., "07:00 AM - 08:15 AM"). If no exact time is mentioned, estimate a logical duration.
    3. Categorize each task into EXACTLY one of these options: ["Study", "Fitness", "Project", "Personal", "Rest"].
    4. Calculate XP based on difficulty/duration (between 25 and 150 XP).

    Return ONLY a raw JSON array of objects with the following keys for each task:
    - "id": integer starting from 1
    - "title": string (concise task title)
    - "time": string (e.g. "09:00 AM - 12:00 PM")
    - "category": string (one of Study, Fitness, Project, Personal, Rest)
    - "xp": integer
    - "completed": false
    """

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            )
        )
        
        parsed_tasks = json.loads(response.text)
        return {"tasks": parsed_tasks}

    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"Error compiling schedule with Gemini AI: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)