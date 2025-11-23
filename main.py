from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
import os
import json
import re

# Load GitHub AI token from .env.local
load_dotenv(dotenv_path=".env.local")
token = os.getenv("GITHUB_TOKEN")
if not token:
    raise ValueError("GITHUB_TOKEN not found in .env.local")

# Define the Pydantic model
class BookingDetails(BaseModel):
    name: str
    date: str
    time: str
    email: str
    topic: str

# messy input text
messy_text = """ 
Hey it is Prodigygenes. 
I am writing to book a consultation for next Tuesday, 
October 12th at 2 PM. My email is bulletoze@gmail.com. 
Oh, and I need to talk about the Q3 marketing budget. 
"""

# Create the OpenAI client pointing to GitHub AI
client = OpenAI(
    base_url="https://models.github.ai/inference",
    api_key=token
)

# Prompt GPT to return JSON only
prompt = f"""
Extract the following fields from the text below and respond **only** with a JSON object (no explanations):
name, date, time, email, topic

Text:
{messy_text}
"""

# Call the chat completion endpoint
response = client.chat.completions.create(
    model="openai/gpt-4o-mini",
    messages=[{"role": "user", "content": prompt}]
)

# Get raw output
text_output = response.choices[0].message.content
if not text_output:
    raise ValueError("No output received from GitHub AI")

# 8️⃣ Clean output in case GPT wrapped it in ```json ... ```
text_output_clean = re.sub(r"```json\s*|\s*```", "", text_output).strip()

# Parse JSON safely
try:
    data = json.loads(text_output_clean)
except json.JSONDecodeError as e:
    print("RAW GPT OUTPUT:", repr(text_output_clean))
    raise ValueError("Failed to parse JSON from GPT output") from e

# Validate and print with Pydantic
booking = BookingDetails(**data)
print(booking.model_dump_json(indent=2))