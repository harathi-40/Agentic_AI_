import os

import pandas as pd
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise RuntimeError("Set GROQ_API_KEY in your environment or .env file.")

client = Groq(api_key=api_key)
completion = client.chat.completions.create(
    messages=[
        {
            "role": "user",
            "content": "Which mutual fund category gives highest returns?",
        }
    ],
    model="llama-3.3-70b-versatile",
)

answer = completion.choices[0].message.content
df = pd.DataFrame(
    {
        "Question": ["Which mutual fund category gives highest returns?"],
        "AI_Answer": [answer],
    }
)
df.to_excel("ai_output.xlsx", index=False)
print("Excel file created: ai_output.xlsx")
