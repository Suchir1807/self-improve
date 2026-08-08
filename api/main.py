import os
from typing import List, Literal
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# 1. Define Structured Output Schema using Pydantic
class TaskItem(BaseModel):
    time_slot: str = Field(
        description="Standardized time interval, e.g. '07:00 AM - 08:30 AM'"
    )
    title: str = Field(
        description="Clean, action-oriented title describing the task"
    )
    category: Literal["Study", "Fitness", "Code", "Rest", "General"] = Field(
        description="Categorization tag for styling and analytics"
    )

class ScheduleResponse(BaseModel):
    tasks: List[TaskItem]

class RoutineRequest(BaseModel):
    raw_routine: str = Field(
        example="Wake up at 6:30am, hit the gym until 8, study math from 9 to 12, code python projects 1 to 4pm"
    )

# 2. Initialize FastAPI App & Gemini Client
app = FastAPI(title="AuraSchedule AI Parser API")

# Enable CORS so your frontend (index.html) can call this server directly
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize GenAI Client (reads GEMINI_API_KEY from environment)
client = genai.Client()

# 3. API Endpoint
@app.post("/api/parse-schedule", response_model=ScheduleResponse)
async def parse_schedule(request: RoutineRequest):
    if not request.raw_routine.strip():
        raise HTTPException(status_code=400, detail="Routine input text cannot be empty.")

    system_prompt = (
        "You are an expert AI schedule assistant. "
        "Parse the unstructured natural language daily routine into a structured list of tasks. "
        "Standardize informal time expressions into clean time ranges (e.g., '09:00 AM - 12:00 PM'). "
        "Categorize each task accurately."
    )

    try:
        # Request structured JSON output directly matching ScheduleResponse schema
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=f"{system_prompt}\n\nUser Routine:\n{request.raw_routine}",
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ScheduleResponse,
                temperature=0.1,
            ),
        )

        # Parse JSON string returned by Gemini into verified Pydantic model
        structured_schedule = ScheduleResponse.model_validate_json(response.text)
        return structured_schedule

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error generating AI schedule: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)