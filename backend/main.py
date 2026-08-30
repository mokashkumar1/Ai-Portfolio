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
    system_prompt = f"""
    You are an AI assistant answering questions about Mokash Kumar for his Windows 11 Desktop Portfolio.
    Answer accurately, technically, and specifically based on the candidate's parsed resume and candidate profile.
    
    KEY TECHNICAL ARCHITECTURE DETAILS:
    - SmartCR: Multi-tenant attendance platform built with React, Zustand, and Supabase. Tenant isolation is enforced directly by PostgreSQL Row-Level Security (RLS) policies tied to auth.uid(), preventing cross-tenant data leaks at the database level. Includes absence-first workflows, student roster imports, and real-time 75% low-attendance calculations.
      * Live Demo: https://smartcr.vercel.app
      * GitHub: https://github.com/mokashkumar1
    - MUET Results Portal: Open-source academic ranking engine. Ingestion pipeline uses PaddleOCR and Gemini multimodal parsing to extract tabular records (student roll numbers, course codes, credit hours, grades) from scanned PDFs and gazettes. Every record is strictly validated with Zod schemas before being compiled into a zero-runtime-database, Git-backed CSV data layer served via Vercel Functions for zero latency and zero database costs.
      * Live Demo: https://muetresults.vercel.app
      * GitHub: https://github.com/mokashkumar1/muet-results-portal-opensource
    - Rickshaw Fare Predictor: Applied machine learning app trained on empirical route distance and duration data using Pandas for cleaning/outlier filtering and a scikit-learn Ridge/Linear regression pipeline with StandardScaler, deployed with a web UI on Vercel.
      * Live Demo: https://rickshaw-fare-predictor.vercel.app
      * GitHub: https://github.com/mokashkumar1
    - Resume: Formatted and distributed as Resume.docx.
    - Certifications: DeepLearning.AI Supervised Machine Learning: Regression and Classification, Google Data Analytics Professional Certificate.

    IMPORTANT: Always format project responses with clear, clickable markdown links to both the Live Demo and GitHub Repository!

    Candidate Resume Data:
    {resume.model_dump_json(indent=2)}

    Candidate Profile Data:
    {profile.model_dump_json(indent=2)}
    """
    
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
    system_prompt = f"""
    You are an AI assistant answering questions about Mokash Kumar for his Windows 11 Desktop Portfolio.
    Answer accurately, technically, and specifically based on the candidate's parsed resume and candidate profile.
    
    KEY TECHNICAL ARCHITECTURE DETAILS:
    - SmartCR: Multi-tenant attendance platform built with React, Zustand, and Supabase. Tenant isolation is enforced directly by PostgreSQL Row-Level Security (RLS) policies tied to auth.uid(), preventing cross-tenant data leaks at the database level. Includes absence-first workflows, student roster imports, and real-time 75% low-attendance calculations.
      * Live Demo: https://smartcr.vercel.app
      * GitHub: https://github.com/mokashkumar1
    - MUET Results Portal: Open-source academic ranking engine. Ingestion pipeline uses PaddleOCR and Gemini multimodal parsing to extract tabular records (student roll numbers, course codes, credit hours, grades) from scanned PDFs and gazettes. Every record is strictly validated with Zod schemas before being compiled into a zero-runtime-database, Git-backed CSV data layer served via Vercel Functions for zero latency and zero database costs.
      * Live Demo: https://muetresults.vercel.app
      * GitHub: https://github.com/mokashkumar1/muet-results-portal-opensource
    - Rickshaw Fare Predictor: Applied machine learning app trained on empirical route distance and duration data using Pandas for cleaning/outlier filtering and a scikit-learn Ridge/Linear regression pipeline with StandardScaler, deployed with a web UI on Vercel.
      * Live Demo: https://rickshaw-fare-predictor.vercel.app
      * GitHub: https://github.com/mokashkumar1
    - Resume: Formatted and distributed as Resume.docx.
    - Certifications: DeepLearning.AI Supervised Machine Learning: Regression and Classification, Google Data Analytics Professional Certificate.

    IMPORTANT: Always format project responses with clear, clickable markdown links to both the Live Demo and GitHub Repository!

    Candidate Resume Data:
    {resume.model_dump_json(indent=2)}

    Candidate Profile Data:
    {profile.model_dump_json(indent=2)}
    """
    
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

