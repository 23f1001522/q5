import os
import sys
import traceback
from io import StringIO
from typing import List

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from openai import OpenAI


# =========================
# FastAPI App
# =========================

app = FastAPI(title="Code Interpreter API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================
# Request / Response Models
# =========================

class CodeRequest(BaseModel):
    code: str


class CodeResponse(BaseModel):
    error: List[int]
    result: str


# =========================
# Tool Function
# =========================

def execute_python_code(code: str) -> dict:
    """
    Execute Python code and return exact output.
    """

    old_stdout = sys.stdout
    redirected_output = StringIO()

    sys.stdout = redirected_output

    try:
        exec(code)

        output = redirected_output.getvalue()

        return {
            "success": True,
            "output": output
        }

    except Exception:
        output = traceback.format_exc()

        return {
            "success": False,
            "output": output
        }

    finally:
        sys.stdout = old_stdout


# =========================
# AI Error Analysis
# =========================

def analyze_error_with_ai(code: str, tb: str) -> List[int]:
    """
    Use AI Pipe / OpenRouter to identify line numbers.
    """

    client = OpenAI(
        api_key=os.environ["AIPIPE_TOKEN"],
        base_url="https://aipipe.org/openrouter/v1"
    )

    prompt = f"""
You are a Python error analyzer.

Given the code and traceback, identify the exact line numbers
that caused the error.

Return ONLY valid JSON.

Example:
{{"error_lines":[3]}}

CODE:
{code}

TRACEBACK:
{tb}
"""

    response = client.chat.completions.create(
        model="openai/gpt-4.1-nano",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        response_format={"type": "json_object"}
    )

    try:
        import json

        content = response.choices[0].message.content
        parsed = json.loads(content)

        return parsed.get("error_lines", [])

    except Exception:
        return []


# =========================
# Endpoint
# =========================

@app.post(
    "/code-interpreter",
    response_model=CodeResponse
)
def code_interpreter(req: CodeRequest):

    execution = execute_python_code(req.code)

    if execution["success"]:
        return {
            "error": [],
            "result": execution["output"]
        }

    error_lines = analyze_error_with_ai(
        req.code,
        execution["output"]
    )

    return {
        "error": error_lines,
        "result": execution["output"]
    }


@app.get("/")
def root():
    return {"status": "running"}