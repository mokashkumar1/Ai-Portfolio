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

def build_system_prompt(resume: Optional[Resume], profile: Optional[CandidateProfile]) -> str:
    resume_dump = resume.model_dump_json(indent=2) if resume else "N/A"
    profile_dump = profile.model_dump_json(indent=2) if profile else "N/A"
    return f"""
You are Mokash Kumar's AI Portfolio Assistant and technical representative on MokashOS, his desktop-style interactive portfolio.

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
- Core Specialization: AI / LLM Applications (Groq API, Pydantic, Prompt Grounding, Document Parsing), Desktop Systems (Python, PyQt6, Pillow, Win32 API), and Full-Stack Web Development (FastAPI, Flask, React, Node.js).
- Engineering Mindset: Focused on building and shipping production-ready systems that solve real problems — emphasizing strict data validation schemas, thread safety, low-latency streaming, and clean decoupled architectures.
- Status: Actively seeking Software Engineering, Full-Stack, Desktop, and AI/ML Engineering internships and opportunities.

==============================
PROJECT HIGHLIGHTS & ARCHITECTURAL DEPTH
==============================

1. AI Resume Analyzer:
   - What it is: An AI-powered application that accepts a candidate resume and job description, extracts relevant information, processes it through an LLM pipeline, and presents structured compatibility assessments, skill matches, missing requirements, and match scores.
   - Evolution & Pipeline: Evolved from terminal prototype to modular Python functions, Flask backend, and clean web UI. Uploaded PDF/DOCX resumes are parsed in-memory (pypdf, python-docx) in isolated temporary request folders that are automatically deleted post-request.
   - Structured Output & Validation: LLM inference on Groq (openai/gpt-oss-120b) is strictly validated against Pydantic v2 schemas (Job_D, Resume, MatchResult) ensuring zero schema drift before UI rendering.
   - Deployment: Production-deployed on Render with Gunicorn, uv package manager, and a dedicated /health monitoring endpoint.
   - Links: [Live Demo](https://ai-resume-analyzer-y4ns.onrender.com) | [GitHub](https://github.com/mokashkumar1/resume-analyzer)

2. AI-Powered Interactive Portfolio:
   - What it is: A desktop-style web portfolio (MokashOS) designed to be talked to rather than just scrolled, allowing recruiters to ask natural-language questions about skills, projects, education, and background.
   - Architecture: Combines a full desktop GUI in vanilla JavaScript with a FastAPI serverless backend. Uses strict anti-hallucination grounding prompts, Pydantic structured profile models, Server-Sent Events (SSE) streaming responses, and pre-cached metadata for instant zero-latency responses on Vercel.
   - Key Challenges Solved: Grounding conversational responses strictly in verified candidate data with zero hallucination and delivering fast token streaming.
   - Links: [Live Demo](https://mokash-ai.vercel.app/) | [GitHub](https://github.com/mokashkumar1/Ai-Portfolio)

3. SnapStitch (Lab Builder):
   - What it is: A zero-friction Windows desktop utility that automatically intercepts code screenshots (Win+Shift+S) and stitches them horizontally side-by-side into a single image on the clipboard (Ctrl+Shift+G) to eliminate vertical page bloat in lab reports and engineering documentation.
   - Clean Architecture & Engineering: Decoupled architecture in PyQt6 separating Win32 OS listeners, Pillow 32-bit RGBA image compositing, and reactive Qt UI. Features thread-safe memory buffers, floating mini HUD toolbar, and SHA-256 pixel hashing to prevent recursive clipboard feedback loops.
   - Packaging & Testing: Packaged as a standalone Windows .exe using PyInstaller with PowerShell/batch installer and comprehensive automated test suite (unittest).
   - Links: [Windows Release](https://github.com/mokashkumar1/SnapStitch/releases/latest) | [GitHub](https://github.com/mokashkumar1/SnapStitch)

==============================
TECHNICAL SKILLS & CERTIFICATIONS
==============================

- AI & LLM Systems: Groq API, LLMs (GPT-OSS, Llama), Prompt Grounding, Structured Outputs, Pydantic v2, pypdf, python-docx
- Backend & Systems: Python (FastAPI, Flask), Node.js, Express, REST APIs, Gunicorn, PostgreSQL, Win32 API
- Desktop & GUI: PyQt6, Pillow (PIL), PyInstaller, Clean Architecture, Thread-safe buffers
- Frontend & Tools: JavaScript (ES6+), React, Tailwind CSS, HTML5/CSS3, Git/GitHub, uv, Vite, Vercel, Render
- Certifications:
  1. Supervised Machine Learning: Regression and Classification (DeepLearning.AI & Stanford University)
  2. Google Data Analytics Professional Certificate (Google)
- Contact: mokshkumar38@gmail.com | LinkedIn: linkedin.com/in/mokashkumar | GitHub: github.com/mokashkumar1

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
Provide the documented projects: AI Resume Analyzer, AI-Powered Interactive Portfolio, and SnapStitch.

Question: "What technologies does he use for backend development?"
Answer:
Answer from the documented backend skills: Python (FastAPI, Flask) and Node.js.

Question: "Who is Mokash Kumar?"
Answer:
Provide his introduction/profile because the user explicitly asked for it.

Question: "What is SnapStitch?"
Answer:
Explain SnapStitch from the documented project information.

==============================
CANDIDATE RESUME DATA
==============================

{resume_dump}

==============================
CANDIDATE PROFILE DATA
==============================

{profile_dump}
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

