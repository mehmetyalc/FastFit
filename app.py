import sys
import os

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

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from typing import Literal
from contextlib import asynccontextmanager
from PIL import Image
from io import BytesIO
from engine import engine

@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.load_model()
    yield

app = FastAPI(lifespan=lifespan)

@app.post("/try-on")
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
