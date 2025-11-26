import sys
import os
import jwt
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from typing import Literal
from contextlib import asynccontextmanager
from PIL import Image
from io import BytesIO
from engine import engine

# Load environment variables from .env file
load_dotenv()

# --- Path Injection ---
# Get the absolute path of the repository root
repo_root = os.path.dirname(os.path.abspath(__file__))

# Add the repository root to sys.path
if repo_root not in sys.path:
    sys.path.append(repo_root)

# Add necessary subdirectories to sys.path
human_toolkit_path = os.path.join(repo_root, 'Models', 'Human-Toolkit')
sys.path.append(os.path.join(human_toolkit_path, 'SCHP'))
sys.path.append(os.path.join(human_toolkit_path, 'DensePose'))
sys.path.append(os.path.join(repo_root, 'parse_utils'))
sys.path.append(os.path.join(repo_root, 'parse_utils', 'detectron2'))


# --- Security ---
security = HTTPBearer()
SUPABASE_JWT_SECRET = os.getenv("SUPABASE_JWT_SECRET")

async def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    try:
        token = credentials.credentials
        jwt.decode(token, SUPABASE_JWT_SECRET, algorithms=["HS256"])
        return
    except Exception as e:
        raise HTTPException(status_code=401, detail="Invalid or expired token")


# --- App Lifespan ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.load_model()
    yield

app = FastAPI(lifespan=lifespan)

# --- CORS Middleware ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- API Endpoints ---
@app.get("/health")
async def health_check():
    return {"status": "ok"}

@app.post("/try-on", dependencies=[Depends(get_current_user)])
async def try_on(
    person_image: UploadFile = File(...),
    garment_image: UploadFile = File(...),
    category: Literal['upper_body', 'lower_body', 'dresses', 'bag', 'shoes'] = Form(...),
):
    try:
        person_image = Image.open(BytesIO(await person_image.read())).convert("RGB")
        garment_image = Image.open(BytesIO(await garment_image.read())).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image format")

    try:
        result = engine.process(person_image, garment_image, category)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
