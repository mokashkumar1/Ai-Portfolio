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

def ask_candidate_question(
    resume: Resume,
    profile: CandidateProfile,
    question: str
) -> str:
    system_prompt = build_system_prompt(resume, profile)
    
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
    system_prompt = build_system_prompt(resume, profile)
    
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

