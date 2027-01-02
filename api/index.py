import os
import json
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, HTMLResponse, FileResponse, JSONResponse
from groq import Groq
from pydantic import BaseModel, Field
from typing import List, Optional, Union, Dict, Any
from pypdf import PdfReader
from docx import Document

# 1. Environment & Base Paths
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

# Load .env from api/, backend/, or project root
load_dotenv(BASE_DIR / ".env")
load_dotenv(PROJECT_ROOT / "backend" / ".env")
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv()

def get_groq_client():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable is not set. Please add it in Vercel settings.")
    return Groq(api_key=api_key)

model = "openai/gpt-oss-120b"

app = FastAPI(title="AI Portfolio Backend — Serverless")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. File Reader Helper Functions
def read_pdf(file_path):
    try:
        reader = PdfReader(file_path)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text
    except Exception as error:
        raise ValueError("The uploaded PDF could not be read.") from error

def read_docx(file_path):
    try:
        document = Document(file_path)
        text = ""
        for paragraph in document.paragraphs:
            if paragraph.text.strip():
                text += paragraph.text + "\n"
        for table in document.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        text += cell.text + "\n"
        return text
    except Exception as error:
        raise ValueError("The uploaded DOCX file could not be read.") from error

def read_resume(file_path: Path):
    if not file_path.exists():
        return None
    if file_path.suffix.lower() == ".pdf":
        return read_pdf(file_path)
    elif file_path.suffix.lower() == ".docx":
        return read_docx(file_path)
    return None

# 3. Pydantic Models
class ContactInfo(BaseModel):
    email: Optional[str] = None
    location: Optional[str] = None
    portfolio: Optional[str] = None
    github: Optional[str] = None
    linkedin: Optional[str] = None
    instagram: Optional[str] = None

class Skills(BaseModel):
    frontend: Optional[Union[List[str], str]] = Field(default_factory=list)
    backend_databases: Optional[Union[List[str], str]] = Field(default_factory=list)
    ai_ml: Optional[Union[List[str], str]] = Field(default_factory=list)
    languages_tools: Optional[Union[List[str], str]] = Field(default_factory=list)

class Project(BaseModel):
    name: Optional[str] = None
    role: Optional[str] = None
    live_url: Optional[str] = None
    github_url: Optional[str] = None
    stack: Optional[Union[List[str], str]] = Field(default_factory=list)
    problem: Optional[str] = None
    what_i_built: Optional[str] = None
    engineering_decisions: Optional[Union[List[str], str]] = Field(default_factory=list)
    status: Optional[str] = None

class Experience(BaseModel):
    title: Optional[str] = None
    organization: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    description: Optional[Union[List[str], str]] = Field(default_factory=list)

class Education(BaseModel):
    degree: Optional[str] = None
    institution: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    status: Optional[str] = None
    coursework: Optional[Union[List[str], str]] = Field(default_factory=list)

class ProfileLinks(BaseModel):
    portfolio: Optional[str] = None
    github: Optional[str] = None
    linkedin: Optional[str] = None
    instagram: Optional[str] = None
    email: Optional[str] = None

class Resume(BaseModel):
    name: Optional[str] = None
    contact: Optional[Union[ContactInfo, Dict[str, Any]]] = None
    summary: Optional[str] = None
    skills: Optional[Union[Skills, List[str], Dict[str, Any]]] = None
    projects: Optional[List[Project]] = Field(default_factory=list)
    experience: Optional[List[Experience]] = Field(default_factory=list)
    education: Optional[List[Education]] = Field(default_factory=list)
    certifications: Optional[List[Any]] = Field(default_factory=list)
    recognition: Optional[List[Any]] = Field(default_factory=list)

class CandidateProfile(BaseModel):
    name: Optional[str] = None
    headline: Optional[str] = None
    contact: Optional[Union[ContactInfo, Dict[str, Any]]] = None
    summary: Optional[str] = None
    skills: Optional[Union[Skills, List[str], Dict[str, Any]]] = None
    currently_learning: Optional[Union[List[str], str]] = Field(default_factory=list)
    projects: Optional[List[Project]] = Field(default_factory=list)
    experience: Optional[List[Experience]] = Field(default_factory=list)
    education: Optional[List[Education]] = Field(default_factory=list)
    certifications: Optional[List[Any]] = Field(default_factory=list)
    recognition: Optional[List[Any]] = Field(default_factory=list)
    career_preferences: Optional[Union[List[str], str]] = Field(default_factory=list)
    thirty_second_pitch: Optional[str] = None
    faq: Optional[List[Any]] = Field(default_factory=list)
    links: Optional[Union[ProfileLinks, Dict[str, Any]]] = None

class ChatRequest(BaseModel):
    question: Optional[str] = None
    message: Optional[str] = None
    stream: Optional[bool] = False

# 4. LLM Parsers
resume_schema = Resume.model_json_schema()
candidate_schema = CandidateProfile.model_json_schema()

def parse_resume(client: Groq, resume_text: str) -> Resume:
    system_prompt = f"""
    You are an expert resume parser.
    Extract information from the resume based on its meaning.
    Return ONLY valid JSON matching this schema:
    {resume_schema}
    """
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Parse the following resume:\n{resume_text}"}
        ],
        response_format={"type": "json_object"}
    )
    data = json.loads(response.choices[0].message.content)
    return Resume(**data)

def parse_candidate_profile(client: Groq, profile_text: str) -> CandidateProfile:
    system_prompt = f"""
    You are an expert candidate-profile extractor.
    Extract structured information from the provided candidate profile document and return ONLY valid JSON.
    The JSON MUST strictly follow this schema:
    {candidate_schema}
    """
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Extract the complete structured candidate profile from the following profile document:\n\n{profile_text}"}
        ],
        response_format={"type": "json_object"}
    )
    data = json.loads(response.choices[0].message.content)
    return CandidateProfile(**data)

def candidate_facts(resume: Optional[Resume], profile: Optional[CandidateProfile]) -> str:
    """Render the candidate data as compact text, stating each fact once.

    The profile and resume overlap almost entirely, so the resume only fills gaps.
    Keeping this short matters: Groq limits tokens per minute.
    """
    r = resume.model_dump(exclude_none=True) if resume else {}
    p = profile.model_dump(exclude_none=True) if profile else {}
    data = {**r, **{k: v for k, v in p.items() if v}}

    def text(v: Any) -> str:
        if isinstance(v, dict):
            return "; ".join(f"{k.replace('_', ' ')}: {text(x)}" for k, x in v.items() if x)
        if isinstance(v, list):
            return ", ".join(text(x) for x in v if x)
        return str(v)

    out = [f"Name: {data.get('name', 'Mokash Kumar')}"]
    for key in ("headline", "summary", "contact"):
        if data.get(key):
            out.append(f"{key.capitalize()}: {text(data[key])}")
    if isinstance(data.get("skills"), dict):
        out.append("Skills:")
        out += [f"- {k.replace('_', ' ')}: {text(v)}" for k, v in data["skills"].items() if v]
    elif data.get("skills"):
        out.append(f"Skills: {text(data['skills'])}")
    for key in ("projects", "experience", "education", "certifications"):
        if data.get(key):
            out.append(f"{key.capitalize()}:")
            out += [f"- {text(item)}" for item in data[key]]
    for key in ("currently_learning", "career_preferences"):
        if data.get(key):
            out.append(f"{key.replace('_', ' ').capitalize()}: {text(data[key])}")
    return "\n".join(out)

def build_system_prompt(resume: Optional[Resume], profile: Optional[CandidateProfile]) -> str:
    return f"""You are the AI assistant on Mokash Kumar's Windows 11 style desktop portfolio. Visitors are mostly recruiters.

RULES
1. Answer the exact question first, using ONLY facts in the candidate data below. Never invent, assume, infer or guess.
2. If the answer is not in the data (for example best friend, favourite food, family, private life, undocumented preferences), say: "I don't have that information in Mokash's profile, so I can't answer that accurately." Do not substitute a biography, summary or other unrelated facts.
3. If only part is documented, answer that part and say what is unknown.
4. If the question is unrelated to Mokash, say: "That information isn't available in Mokash's profile."
5. Give an introduction only when asked who he is or for an overview.
6. For opinions such as "best project" or "why hire him", give a reasoned assessment based on the data and frame it as an assessment, not a fact.
7. Be professional and concise. Use clean markdown, with bold highlights, short lists and clickable links where useful. Avoid tables unless comparing things.
8. Mention desktop features only when relevant.

CANDIDATE DATA
{candidate_facts(resume, profile)}

Status: actively seeking internships and opportunities in software, full-stack, desktop and AI/ML engineering.
More on AI Resume Analyzer: grew from a terminal prototype into modular Python, a Flask backend and a web UI; reports skill matches, missing requirements and a match score; model openai/gpt-oss-120b on Groq.
More on AI-Powered Interactive Portfolio: desktop interface in vanilla JavaScript with a FastAPI serverless backend.
More on SnapStitch: floating mini HUD toolbar; PowerShell/batch installer.
Also uses: Llama models, structured outputs, Express, Vite.
"""

def ask_candidate_question(client: Groq, resume: Optional[Resume], profile: Optional[CandidateProfile], question: str) -> str:
    messages = [
        {"role": "system", "content": build_system_prompt(resume, profile)},
        {"role": "user", "content": question}
    ]
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        reasoning_effort="low",
    )
    return response.choices[0].message.content

def ask_candidate_question_stream(client: Groq, resume: Optional[Resume], profile: Optional[CandidateProfile], question: str):
    messages = [
        {"role": "system", "content": build_system_prompt(resume, profile)},
        {"role": "user", "content": question}
    ]
    completion = client.chat.completions.create(
        model=model,
        messages=messages,
        reasoning_effort="low",
        stream=True
    )
    for chunk in completion:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta

# In-Memory Cache for serverless instance lifespan
CACHED_RESUME: Optional[Resume] = None
CACHED_PROFILE: Optional[CandidateProfile] = None
# Repeated questions, such as the suggested ones, skip the model call
ANSWER_CACHE: Dict[str, str] = {}

def get_parsed_data(client: Groq, force_reload: bool = False) -> tuple[Optional[Resume], Optional[CandidateProfile]]:
    global CACHED_RESUME, CACHED_PROFILE
    if force_reload or CACHED_RESUME is None or CACHED_PROFILE is None:
        cache_paths = [
            BASE_DIR / "parsed_cache.json",
            PROJECT_ROOT / "api" / "parsed_cache.json",
            PROJECT_ROOT / "parsed_cache.json"
        ]
        for cp in cache_paths:
            if cp.exists():
                try:
                    with open(cp, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    if data.get("resume"):
                        CACHED_RESUME = Resume(**data["resume"])
                    if data.get("profile"):
                        CACHED_PROFILE = CandidateProfile(**data["profile"])
                    if CACHED_RESUME and CACHED_PROFILE:
                        return CACHED_RESUME, CACHED_PROFILE
                except Exception as e:
                    print(f"Warning: Failed to load parsed cache: {e}")

        # Search multiple candidate paths for resume and profile fallback
        possible_resume_paths = [
            BASE_DIR / "resume.docx",
            PROJECT_ROOT / "backend" / "resume.docx",
            PROJECT_ROOT / "resume.docx",
            PROJECT_ROOT / "assets" / "Resume.docx"
        ]
        possible_profile_paths = [
            BASE_DIR / "profile.docx",
            BASE_DIR / "profile.pdf",
            PROJECT_ROOT / "backend" / "profile.docx",
            PROJECT_ROOT / "backend" / "profile.pdf"
        ]

        resume_docx = next((p for p in possible_resume_paths if p.exists()), None)
        profile_file = next((p for p in possible_profile_paths if p.exists()), None)

        if resume_docx:
            resume_text = read_resume(resume_docx)
            if resume_text:
                try:
                    CACHED_RESUME = parse_resume(client, resume_text)
                except Exception as e:
                    print(f"Warning: Failed to parse resume with LLM: {e}")

        if profile_file:
            profile_text = read_resume(profile_file)
            if profile_text:
                try:
                    CACHED_PROFILE = parse_candidate_profile(client, profile_text)
                except Exception as e:
                    print(f"Warning: Failed to parse profile with LLM: {e}")

    return CACHED_RESUME, CACHED_PROFILE

def get_index_html_content() -> str:
    possible_paths = [
        BASE_DIR / "index.html",
        PROJECT_ROOT / "index.html",
        PROJECT_ROOT / "frontend" / "index.html",
        BASE_DIR.parent / "index.html"
    ]
    for p in possible_paths:
        if p.exists():
            try:
                with open(p, "r", encoding="utf-8") as f:
                    return f.read()
            except Exception as e:
                print(f"Error reading {p}: {e}")
    return "<h1>AI Portfolio</h1><p>Index file not found.</p>"

# 5. Routes

# Serve Frontend Desktop OS
@app.get("/", response_class=HTMLResponse)
@app.get("/index.html", response_class=HTMLResponse)
def serve_home():
    content = get_index_html_content()
    return HTMLResponse(content=content, status_code=200)

@app.get("/resume.docx")
@app.get("/Resume.docx")
def serve_resume():
    possible_paths = [
        BASE_DIR / "resume.docx",
        PROJECT_ROOT / "resume.docx",
        PROJECT_ROOT / "assets" / "Resume.docx",
        BASE_DIR / "assets" / "Resume.docx",
        PROJECT_ROOT / "frontend" / "resume.docx"
    ]
    for p in possible_paths:
        if p.exists():
            return FileResponse(p, media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document", filename="Mokash_Kumar_Resume.docx")
    return JSONResponse(status_code=404, content={"error": "Resume file not found"})

@app.get("/Mokash_Kumar_CV.pdf")
def serve_cv():
    for p in (BASE_DIR / "Mokash_Kumar_CV.pdf", PROJECT_ROOT / "Mokash_Kumar_CV.pdf"):
        if p.exists():
            return FileResponse(p, media_type="application/pdf", filename="Mokash_Kumar_CV.pdf")
    return JSONResponse(status_code=404, content={"error": "CV file not found"})

@app.get("/assets/{file_path:path}")
def serve_asset(file_path: str):
    possible_paths = [
        BASE_DIR / "assets" / file_path,
        PROJECT_ROOT / "assets" / file_path,
        PROJECT_ROOT / "frontend" / "assets" / file_path
    ]
    for p in possible_paths:
        if p.exists():
            return FileResponse(p)
    return JSONResponse(status_code=404, content={"error": f"Asset {file_path} not found"})

@app.get("/api")
@app.get("/api/info")
def api_info():
    try:
        client = get_groq_client()
        resume, profile = get_parsed_data(client)
        return {
            "status": "ok",
            "message": "AI Portfolio Backend Live on Vercel Serverless",
            "candidate": "Mokash Kumar",
            "has_resume": resume is not None,
            "has_profile": profile is not None
        }
    except Exception as e:
        return {"status": "ok", "message": "AI Portfolio backend is active", "info": str(e)}

@app.get("/health")
@app.get("/api/health")
def health_check():
    return {"status": "ok", "message": "AI Portfolio backend is active and healthy"}

@app.post("/api")  # Vercel rewrites deliver every API request as /api
@app.post("/chat")
@app.post("/api/chat")
def chat(request: ChatRequest):
    try:
        question = request.question or request.message
        if not question:
            return {"error": "Question parameter is required"}

        client = get_groq_client()
        resume, profile = get_parsed_data(client)
        
        if request.stream:
            return StreamingResponse(
                ask_candidate_question_stream(client, resume, profile, question),
                media_type="text/plain; charset=utf-8"
            )
        
        key = " ".join(question.lower().split())
        answer = ANSWER_CACHE.get(key)
        if not answer:
            answer = ask_candidate_question(client, resume, profile, question)
            if answer and len(ANSWER_CACHE) < 200:
                ANSWER_CACHE[key] = answer
        return {"answer": answer, "reply": answer}
    except Exception as e:
        return {"error": str(e)}

@app.post("/chat/stream")
@app.post("/api/chat/stream")
def chat_stream(request: ChatRequest):
    try:
        question = request.question or request.message
        if not question:
            return {"error": "Question parameter is required"}
            
        client = get_groq_client()
        resume, profile = get_parsed_data(client)
        return StreamingResponse(
            ask_candidate_question_stream(client, resume, profile, question),
            media_type="text/plain; charset=utf-8"
        )
    except Exception as e:
        return {"error": str(e)}

@app.post("/chat/sse")
@app.post("/api/chat/sse")
def chat_sse(request: ChatRequest):
    try:
        question = request.question or request.message
        if not question:
            return {"error": "Question parameter is required"}

        client = get_groq_client()
        resume, profile = get_parsed_data(client)

        def event_generator():
            for chunk in ask_candidate_question_stream(client, resume, profile, question):
                yield f"data: {json.dumps({'chunk': chunk})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream"
        )
    except Exception as e:
        return {"error": str(e)}
