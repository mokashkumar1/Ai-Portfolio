import os 
import json
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from groq import Groq
from pydantic import BaseModel, Field
from typing import List, Optional, Union, Dict, Any
from pypdf import PdfReader
from docx import Document

# 1. Environment and Setup
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
load_dotenv()
my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("GROQ_API_KEY environment variable is not set.")

client = Groq(api_key=my_api_key)
model = "openai/gpt-oss-120b"

app = FastAPI(title="AI Portfolio Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health_check():
    return {"status": "ok", "message": "AI Portfolio backend is active and healthy"}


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

def read_resume(file_path):
    if file_path.suffix.lower() == ".pdf":
        return read_pdf(file_path)
    elif file_path.suffix.lower() == ".docx":
        return read_docx(file_path)
    else:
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


class Certification(BaseModel):
    name: Optional[str] = None
    issuer: Optional[str] = None
    verification_url: Optional[str] = None


class Recognition(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None


class FAQ(BaseModel):
    question: Optional[str] = None
    answer: Optional[str] = None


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
    question: str
    stream: Optional[bool] = False

# 4. LLM Parser & Question Functions
resume_schema = Resume.model_json_schema()

def parse_resume(resume_text):
    system_prompt = f"""
    You are an expert resume parser.
    Extract information from the resume based on its meaning.
    Return ONLY valid JSON matching this schema:
    {resume_schema}
    """
    user_prompt = f"Parse the following resume:\n{resume_text}"
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    
    response = client.chat.completions.create(
        model=model, 
        messages=messages, 
        response_format={"type": "json_object"}
    )
    raw_output = response.choices[0].message.content
    data = json.loads(raw_output)
    return Resume(**data)

candidate_schema = CandidateProfile.model_json_schema()

def parse_candidate_profile(profile_text):
    system_prompt = f"""
    You are an expert candidate-profile extractor.
    Extract structured information from the provided candidate profile document and return ONLY valid JSON.
    The JSON MUST strictly follow this schema:
    {candidate_schema}
    """

    user_prompt = f"Extract the complete structured candidate profile from the following profile document:\n\n{profile_text}"

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        response_format={"type": "json_object"}
    )

    raw_output = response.choices[0].message.content
    data = json.loads(raw_output)
    return CandidateProfile(**data)

def ask_candidate_question(
    resume: Resume,
    profile: CandidateProfile,
    question: str
) -> str:
    system_prompt = f"""You are Mokash Kumar's AI Portfolio Assistant and technical representative on his Windows 11 Desktop Portfolio.
Your mission is to represent Mokash to recruiters, hiring managers, engineering leaders, and visitors in an articulate, technically deep, and engaging manner.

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
RESPONSE RULES & GUIDELINES
==============================
1. Targeted & Direct Responses: When asked subjective questions like "What is your best project?", "Why should we hire Mokash?", or "Explain your AI experience", DO NOT just return a generic static bulleted list of all projects. Directly answer the question with technical insight and reasoning:
   - For "Best project": Recommend **SmartCR** for full-stack engineering & PostgreSQL RLS multi-tenancy, and **MUET Results Portal** for complex multimodal OCR ingestion and zero-cost serverless pipelines.
2. Formatting: Use clean markdown with clear structure, bold highlights, and clickable markdown links ([Live Demo](URL), [GitHub](URL)).
3. Tone: Professional, technically confident, insightful, and concise (2-4 well-structured paragraphs/sections).
4. Interactive Hints: Occasionally invite the user to check out apps on this Windows 11 desktop (e.g. File Explorer, Resume viewer, Terminal).

Candidate Resume Data:
{resume.model_dump_json(indent=2)}

Candidate Profile Data:
{profile.model_dump_json(indent=2)}"""
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question}
    ]
    
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        stream=True
    )

    answer = ""
    for chunk in stream:
        content = chunk.choices[0].delta.content
        if content:
            print(content, end="", flush=True)
            answer += content

    return answer

def ask_candidate_question_stream(
    resume: Resume,
    profile: CandidateProfile,
    question: str
):
    system_prompt = f"""You are Mokash Kumar's AI Portfolio Assistant and technical representative on his Windows 11 Desktop Portfolio.
Your mission is to represent Mokash to recruiters, hiring managers, engineering leaders, and visitors in an articulate, technically deep, and engaging manner.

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
RESPONSE RULES & GUIDELINES
==============================
1. Targeted & Direct Responses: When asked subjective questions like "What is your best project?", "Why should we hire Mokash?", or "Explain your AI experience", DO NOT just return a generic static bulleted list of all projects. Directly answer the question with technical insight and reasoning:
   - For "Best project": Recommend **SmartCR** for full-stack engineering & PostgreSQL RLS multi-tenancy, and **MUET Results Portal** for complex multimodal OCR ingestion and zero-cost serverless pipelines.
2. Formatting: Use clean markdown with clear structure, bold highlights, and clickable markdown links ([Live Demo](URL), [GitHub](URL)).
3. Tone: Professional, technically confident, insightful, and concise (2-4 well-structured paragraphs/sections).
4. Interactive Hints: Occasionally invite the user to check out apps on this Windows 11 desktop (e.g. File Explorer, Resume viewer, Terminal).

Candidate Resume Data:
{resume.model_dump_json(indent=2)}

Candidate Profile Data:
{profile.model_dump_json(indent=2)}"""
    
    messages = [
        {"role": "system", "content": system_prompt},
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

# Global In-Memory Cache
CACHED_RESUME: Optional[Resume] = None
CACHED_PROFILE: Optional[CandidateProfile] = None

def get_parsed_data(force_reload: bool = False) -> tuple[Resume, CandidateProfile]:
    global CACHED_RESUME, CACHED_PROFILE
    if force_reload or CACHED_RESUME is None or CACHED_PROFILE is None:
        resume_docx = BASE_DIR / "resume.docx"
        profile_file = BASE_DIR / "profile.docx"

        if not profile_file.exists():
            if (BASE_DIR / "profile.pdf").exists():
                profile_file = BASE_DIR / "profile.pdf"
            elif (BASE_DIR / "linkedin.pdf").exists():
                profile_file = BASE_DIR / "linkedin.pdf"

        resume_text = read_resume(resume_docx)
        profile_text = read_resume(profile_file)

        if not resume_text:
            raise ValueError(f"Could not read resume file from {resume_docx}")
        if not profile_text:
            raise ValueError(f"Could not read profile file from {profile_file}")

        CACHED_RESUME = parse_resume(resume_text)
        CACHED_PROFILE = parse_candidate_profile(profile_text)

    return CACHED_RESUME, CACHED_PROFILE

# 5. FastAPI Endpoints
@app.get("/")
def home():
    try:
        resume, profile = get_parsed_data()
        return {
            "message": "MOKSH KUMAR",
            "resume": resume,
            "profile": profile
        }
    except Exception as e:
        return {"error": str(e)}

@app.post("/chat")
def chat(request: ChatRequest):
    try:
        resume, profile = get_parsed_data()
        if request.stream:
            return StreamingResponse(
                ask_candidate_question_stream(resume, profile, request.question),
                media_type="text/plain; charset=utf-8"
            )
        answer = ask_candidate_question(resume, profile, request.question)
        return {"answer": answer}
    except Exception as e:
        return {"error": str(e)}

@app.post("/chat/stream")
def chat_stream(request: ChatRequest):
    try:
        resume, profile = get_parsed_data()
        return StreamingResponse(
            ask_candidate_question_stream(resume, profile, request.question),
            media_type="text/plain; charset=utf-8"
        )
    except Exception as e:
        return {"error": str(e)}

@app.get("/chat/stream")
def chat_stream_get(question: str):
    try:
        resume, profile = get_parsed_data()
        return StreamingResponse(
            ask_candidate_question_stream(resume, profile, question),
            media_type="text/plain; charset=utf-8"
        )
    except Exception as e:
        return {"error": str(e)}

@app.post("/chat/sse")
def chat_sse(request: ChatRequest):
    try:
        resume, profile = get_parsed_data()
        def event_generator():
            for chunk in ask_candidate_question_stream(resume, profile, request.question):
                yield f"data: {json.dumps({'chunk': chunk})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream"
        )
    except Exception as e:
        return {"error": str(e)}

