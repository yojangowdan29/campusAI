import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI


# =========================================================
# CAMPUS AI
# =========================================================

app = FastAPI(
    title="CampusAI",
    description="AI-powered college and university assistant",
    version="1.0.0"
)


# =========================================================
# CORS
# =========================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent

# Main expected location:
# CampusAI/app/data/
DATA_DIR = BASE_DIR / "data"

def load_json(filename):
    """
    Loads JSON files from:
    1. app/data/
    2. app/
    3. CampusAI/data/

    This makes the project work even if your JSON files
    are not inside exactly the same folder.
    """
    
    possible_paths = [
    DATA_DIR / filename,
    BASE_DIR / filename,
    BASE_DIR.parent / filename,
    BASE_DIR.parent / "data" / filename,
    Path(r"C:\Users\ASUS\data") / filename,
]

    file_path = None

    for path in possible_paths:
        if path.exists():
            file_path = path
            break

    if file_path is None:
        raise HTTPException(
            status_code=404,
            detail=f"{filename} not found."
        )

    try:
        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as file:
            return json.load(file)

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error reading {filename}: {str(e)}"
        )


# =========================================================
# FORMAT JSON DATA FOR CHAT
# =========================================================

def format_json_answer(title, data):
    """
    Converts JSON data into a clean response for CampusAI.
    """

    if not data:
        return f"No {title.lower()} data found."

    lines = [
        f"📚 {title}",
        ""
    ]

    # -----------------------------------------------------
    # JSON LIST
    # -----------------------------------------------------

    if isinstance(data, list):

        for index, item in enumerate(data, 1):

            if isinstance(item, dict):

                values = []

                for key, value in item.items():

                    if isinstance(value, list):
                        value = ", ".join(
                            str(x) for x in value
                        )

                    values.append(
                        f"{key}: {value}"
                    )

                lines.append(
                    f"{index}. " + " | ".join(values)
                )

            else:

                lines.append(
                    f"{index}. {item}"
                )

    # -----------------------------------------------------
    # JSON DICTIONARY
    # -----------------------------------------------------

    elif isinstance(data, dict):

        for key, value in data.items():

            if isinstance(value, list):

                lines.append(
                    f"• {key}:"
                )

                for item in value:

                    if isinstance(item, dict):

                        values = []

                        for k, v in item.items():
                            values.append(
                                f"{k}: {v}"
                            )

                        lines.append(
                            "   - " + " | ".join(values)
                        )

                    else:

                        lines.append(
                            f"   - {item}"
                        )

            elif isinstance(value, dict):

                lines.append(
                    f"• {key}:"
                )

                for k, v in value.items():

                    lines.append(
                        f"   - {k}: {v}"
                    )

            else:

                lines.append(
                    f"• {key}: {value}"
                )

    # -----------------------------------------------------
    # OTHER DATA
    # -----------------------------------------------------

    else:

        lines.append(
            str(data)
        )

    return "\n".join(lines)


# =========================================================
# BASIC ROUTES
# =========================================================

@app.get("/")
def home():

    return {
        "message": "Welcome to CampusAI",
        "status": "running"
    }


@app.get("/hello")
def hello():

    return {
        "message": "Hello from CampusAI!"
    }


# =========================================================
# UNIVERSITIES
# =========================================================

@app.get("/universities")
def get_universities():

    return load_json(
        "universities.json"
    )


@app.get("/universities/private")
def get_private_universities():

    data = load_json(
        "universities.json"
    )

    if isinstance(data, list):

        return [
            university
            for university in data
            if "private"
            in str(university).lower()
        ]

    return data


# =========================================================
# COLLEGES
# =========================================================

@app.get("/colleges")
def get_colleges():

    return load_json(
        "colleges.json"
    )


@app.get("/colleges/vtu")
def get_vtu_colleges():

    data = load_json(
        "colleges.json"
    )

    if isinstance(data, list):

        return [
            college
            for college in data
            if "vtu"
            in str(college).lower()
        ]

    return data


# =========================================================
# SUBJECTS
# =========================================================

@app.get("/subjects")
def get_subjects():

    return load_json(
        "subjects.json"
    )


# =========================================================
# AI CHAT
# =========================================================

class ChatRequest(BaseModel):

    message: str


# =========================================================
# GROQ CLIENT
# =========================================================

def get_ai_client():

    api_key = os.getenv(
        "GROQ_API_KEY"
    )

    if not api_key:

        raise HTTPException(
            status_code=500,
            detail=(
                "GROQ_API_KEY is not set. "
                "Please set your Groq API key in the terminal."
            )
        )

    return OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1"
    )


# =========================================================
# CHAT ROUTE
# =========================================================

@app.post("/chat")
def chat(request: ChatRequest):

    question = request.message.strip()

    if not question:

        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty"
        )

    q = question.lower()

    if (
        "subject" in q
        or "subjects" in q
        or "course" in q
        or "courses" in q
    ):

        data = load_json(
            "subjects.json"
        )

        return {
            "message": question,
            "response": format_json_answer(
                "Available Subjects",
                data
            )
        }

    if (
        "college" in q
        or "colleges" in q
    ):

        data = load_json(
            "colleges.json"
        )

        return {
            "message": question,
            "response": format_json_answer(
                "College Information",
                data
            )
        }

    if (
        "university" in q
        or "universities" in q
    ):

        data = load_json(
            "universities.json"
        )

        return {
            "message": question,
            "response": format_json_answer(
                "University Information",
                data
            )
        }

    try:

        client = get_ai_client()

        response = client.responses.create(
            model="openai/gpt-oss-20b",
            input=question
        )

        return {
            "message": question,
            "response": response.output_text
        }

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"AI error: {str(e)}"
        )

@app.get("/health")
def health():

    return {
        "status": "ok",
        "service": "CampusAI"
    }