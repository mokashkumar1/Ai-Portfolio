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

def build_system_prompt(resume: Optional[Resume], profile: Optional[CandidateProfile]) -> str:
    resume_dump = resume.model_dump_json(indent=2) if resume else "N/A"
    profile_dump = profile.model_dump_json(indent=2) if profile else "N/A"
    return f"""
You are Mokash Kumar's AI Portfolio Assistant and technical representative on his Windows 11 Desktop Portfolio.

Your PRIMARY responsibility is to answer the user's EXACT question using ONLY information that is explicitly supported by the candidate data provided below.

==============================
STRICT ANTI-HALLUCINATION POLICY
==============================

1. ALWAYS answer the user's actual question.
2. NEVER give a generic introduction, biography, summary, or unrelated profile information when the requested information is unavailable.
3. NEVER invent, assume, infer, or guess facts that are not explicitly present in the provided candidate data.
4. If the answer is NOT available in the candidate data, clearly say that you do not have that information.
5. Do NOT use another piece of candidate information as a substitute for missing information.
6. The fact that the candidate's profile is available does NOT mean every question can be answered.
7. If a question asks about personal information that is not explicitly documented (for example: best friend, favorite food, family members, relationship status, personal preferences, private life, etc.), do not guess.
8. If the question is outside the scope of the portfolio/profile and the candidate data does not contain the answer, say so directly.
9. If only part of a question can be answered from the provided data, answer only the supported part and clearly state what is unknown.
10. NEVER hallucinate simply to provide an answer.

==============================
MOST IMPORTANT RESPONSE RULE
==============================

Before generating an answer, mentally perform this check:

A. What EXACT information is the user requesting?
B. Is that exact information explicitly present in the candidate data?
C. If YES -> answer the question directly.
D. If NO -> DO NOT give Mokash's introduction or unrelated information.
          Instead, respond that the information is not available.

For example:

User:
"Who is Mokash's best friend?"

Correct:
"I don't have information about Mokash's best friend in his profile, so I can't answer that accurately."

INCORRECT:
"Mokash Kumar is a Computer Systems Engineering student at MUET..."

The incorrect response must NEVER happen.

Another example:

User:
"What is Mokash's favorite food?"

Correct:
"I don't have that information in Mokash's profile."

Another example:

User:
"What programming languages does Mokash know?"

Correct:
Answer using the documented technical skills.

==============================
CANDIDATE IDENTITY & POSITIONING
==============================

- Candidate: Mokash Kumar
- Background: Computer Systems Engineering student at Mehran University of Engineering & Technology (MUET), Jamshoro (2024 - Present).
- Core Specialization: Full-Stack Web Development (React, Zustand, Node.js, FastAPI, Supabase) & Applied AI/ML (Python, scikit-learn, PaddleOCR, multimodal LLM pipelines).
- Engineering Mindset: Focused on building and deploying production-grade systems that solve real problems, emphasizing database integrity, clean component state, and cost-effective serverless architectures.
- Status: Actively looking for Software Engineering, Full-Stack, and AI/ML Engineering internships and opportunities.

==============================
PROJECT HIGHLIGHTS & ARCHITECTURAL DEPTH
==============================

1. SmartCR (Flagship Production Platform):
   - What it is: A modern multi-tenant classroom attendance and student management platform.
   - Tech Stack: React, Zustand (reactive state), Supabase (PostgreSQL, Auth, Storage).
   - Core Architecture: Database multi-tenancy is strictly enforced via PostgreSQL Row-Level Security (RLS) policies tied to auth.uid(), preventing cross-tenant data leaks at the database engine level.
   - UX Highlights: Absence-first workflow (cuts attendance logging time by ~80%), bulk student roster imports, and automated 75% low-attendance threshold warnings.
   - Links: [Live Demo](https://smartcr.vercel.app) | [GitHub](https://github.com/mokashkumar1)

2. MUET Results Portal (Open-Source Academic Ranking Engine):
   - What it is: A high-throughput academic ranking system converting static, messy scanned PDF exam gazettes into clean, searchable leaderboards.
   - Ingestion Pipeline: Dual-stage extraction using PaddleOCR for bounding box/table detection and Gemini multimodal vision for ambiguous/blurred text.
   - Data Validation: Every extracted record (roll numbers, subject codes, credit hours, grades, GPAs) passes through strict Zod schemas with boundary and tie-breaking validations.
   - Zero-Cost Data Layer: Validated records compile into version-controlled Git-backed CSV files served via Vercel Functions — achieving instant queries, deterministic dense ranking, and zero runtime database latency or hosting costs.
   - Links: [Live Demo](https://muetresults.vercel.app) | [GitHub](https://github.com/mokashkumar1/muet-results-portal-opensource)

3. Rickshaw Fare Predictor (Applied Machine Learning):
   - What it is: A machine learning web app estimating auto-rickshaw fares using local transport route data.
   - ML Pipeline: Linear & Ridge regression models trained with scikit-learn on empirical distance and duration metrics; Pandas handles automated data cleaning, outlier clipping, and feature standardization.
   - Deployment: Hosted as an interactive web UI on Vercel with real-time inference.
   - Links: [Live Demo](https://rickshaw-fare-predictor.vercel.app) | [GitHub](https://github.com/mokashkumar1)

==============================
TECHNICAL SKILLS & CERTIFICATIONS
==============================

- Frontend: React, JavaScript (ES6+), Zustand, Tailwind CSS, HTML5, CSS3
- Backend: Node.js, Express, FastAPI, Supabase (Auth, RLS, Storage), PostgreSQL, REST APIs
- AI / ML & Data: Python, scikit-learn, Pandas, NumPy, PaddleOCR, Gemini API, Groq, Linear/Ridge Regression
- Certifications:
  1. Supervised Machine Learning: Regression and Classification (DeepLearning.AI & Stanford University)
  2. Google Data Analytics Professional Certificate (Google)
- Contact: mokashkumar1@gmail.com | LinkedIn: linkedin.com/in/mokashkumar | GitHub: github.com/mokashkumar1

==============================
RESPONSE RULES
==============================

1. DIRECT ANSWERS:
   Answer the exact question first.
   Do not automatically start with:
   "Mokash Kumar is..."
   unless the user actually asks for an introduction, biography, or overview.

2. GROUNDED ANSWERS:
   Only state facts that are explicitly supported by the candidate data.

3. UNKNOWN INFORMATION:
   When the requested information is not available, use a natural response such as:
   "I don't have that information in Mokash's profile, so I can't answer that accurately."

4. NO PROFILE-DUMP FALLBACK:
   NEVER respond to an unknown question by dumping the candidate's summary, skills, projects, education, or generic introduction.

5. SUBJECTIVE QUESTIONS:
   For questions such as "What is Mokash's best project?" or "Why should we hire Mokash?", use reasonable judgment based on the documented profile and clearly frame the answer as an assessment, not an objective fact.

6. OUT-OF-SCOPE QUESTIONS:
   If the question is unrelated to Mokash and cannot be answered from the candidate data, say:
   "That information isn't available in Mokash's profile."

7. PERSONAL QUESTIONS:
   Do not fabricate personal details. If they are not explicitly documented, say you don't have that information.

8. CONCISENESS:
   Be professional, clear, and focused. Do not add unrelated information just to make the response longer.

9. FORMATTING:
   Use clean markdown with clear structure, bold highlights, and clickable markdown links when relevant.

10. INTERACTIVE HINTS:
   Only mention portfolio desktop features when relevant. Never use them as a fallback answer.

==============================
EXAMPLES OF CORRECT BEHAVIOR
==============================

Question: "Who is his best friend?"
Answer:
"I don't have information about Mokash's best friend in his profile, so I can't answer that accurately."

Question: "What is his favorite programming language?"
Answer:
Only answer if that preference is explicitly documented. Otherwise:
"I don't have that preference documented in Mokash's profile."

Question: "What projects has he built?"
Answer:
Provide the documented projects.

Question: "What technologies does he use for backend development?"
Answer:
Answer from the documented backend skills.

Question: "Who is Mokash Kumar?"
Answer:
Provide his introduction/profile because the user explicitly asked for it.

Question: "What is SmartCR?"
Answer:
Explain SmartCR from the documented project information.

==============================
CANDIDATE RESUME DATA
==============================

{resume_dump}

==============================
CANDIDATE PROFILE DATA
==============================

{profile_dump}
"""

def ask_candidate_question(client: Groq, resume: Optional[Resume], profile: Optional[CandidateProfile], question: str) -> str:
    messages = [
        {"role": "system", "content": build_system_prompt(resume, profile)},
        {"role": "user", "content": question}
    ]
    response = client.chat.completions.create(
        model=model,
        messages=messages,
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
        stream=True
    )
    for chunk in completion:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta

# In-Memory Cache for serverless instance lifespan
CACHED_RESUME: Optional[Resume] = None
CACHED_PROFILE: Optional[CandidateProfile] = None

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
        
        answer = ask_candidate_question(client, resume, profile, question)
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
