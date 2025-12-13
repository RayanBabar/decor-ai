import uuid
from io import BytesIO
from pathlib import Path
from typing import Annotated, List

from PIL import Image
from pydantic import BaseModel
from google import genai
from google.genai.types import (
    GenerateContentConfig,
    Modality,
    Tool,
    GoogleSearch,
)

from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse

from dotenv import load_dotenv

load_dotenv(override=True)

# Initialize the client
client = genai.Client()

UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


# --- Pydantic Models for Response Structure ---
class FurnitureItem(BaseModel):
    name: str
    estimated_price: float
    amazon_link: str


class DetectionResponse(BaseModel):
    items: List[FurnitureItem]
    currency: str = "USD"


# --- Transformation Function (Gemini 3 Pro Image) ---
def transform_image(
    file_data: bytes,
    file_ext: str,
    room_type: str,
    style: str,
    colors: str,
) -> dict:
    """
    Transforms an interior room image using Gemini 3 Pro Image's native capabilities.
    """
    input_uid = str(uuid.uuid4())
    input_path = UPLOAD_DIR / f"{input_uid}.{file_ext}"

    with open(input_path, "wb") as f:
        f.write(file_data)

    output_uid = str(uuid.uuid4())
    output_path = OUTPUT_DIR / f"{output_uid}.jpg"

    prompt = (
        f"Redesign this {room_type} photograph in the '{style}' interior design style, "
        f"using a color palette of: {colors}. "
        f"Preserve the original room layout, windows, doors, and perspective strictly. "
        f"Only update materials, textures, lighting, and furniture to match the style."
    )

    try:
        img = Image.open(input_path)

        # Using gemini-3-pro-image-preview which supports native image output and editing
        response = client.models.generate_content(
            model="gemini-3-pro-image-preview",
            contents=[prompt, img],
            config=GenerateContentConfig(
                response_modalities=[Modality.IMAGE],
            ),
        )

        candidate = response.candidates[0]
        for part in candidate.content.parts:
            if part.inline_data and part.inline_data.data:
                img_out = Image.open(BytesIO(part.inline_data.data))
                img_out.save(output_path)
                break
        else:
            raise RuntimeError("No image found in Gemini 2.5 response.")

        return {
            "input_uid": input_uid,
            "output_uid": output_uid,
            "output_path": output_path,
        }

    except Exception as e:
        raise RuntimeError(f"Image transformation failed: {e}")


# --- Updated Detection Function with Fallback & JSON Fix ---
def detect_furniture_prices(file_data: bytes, file_ext: str) -> DetectionResponse:
    """
    Detects items using Gemini 3 Pro with Google Search tool integration.
    """
    input_uid = str(uuid.uuid4())
    input_path = UPLOAD_DIR / f"{input_uid}.{file_ext}"

    with open(input_path, "wb") as f:
        f.write(file_data)

    img = Image.open(input_path)

    try:            
        # Base prompt
        base_prompt = (
            "Analyze this room image and identify the key furniture and decor items. "
            "For each item, use the built-in Google Search tool to find its current real-time market price and a purchase link (preferably Amazon). "
            "Return a JSON object with a list of items, where each item has: "
            "'name', 'estimated_price', and 'amazon_link'."
        )
        # 3.0 Pro supports Search + Structured Output natively.
        config = GenerateContentConfig(
            tools=[Tool(google_search=GoogleSearch())],
            response_mime_type="application/json",
            response_schema=DetectionResponse,
        )
        prompt = base_prompt

        # Make the API call
        response = client.models.generate_content(
            model="gemini-3-pro-preview",
            contents=[prompt, img],
            config=config,
        )

        # --- Response Parsing Logic ---
        result = response.parsed
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


app = FastAPI()


@app.post("/transform")
async def transform_endpoint(
    file: Annotated[UploadFile, File(...)],
    room_type: Annotated[str, Form(...)],
    style: Annotated[str, Form(...)],
    colors: Annotated[str, Form(...)],
):
    ext = file.filename.split(".")[-1].lower()
    if ext not in {"jpg", "jpeg", "png"}:
        raise HTTPException(status_code=400, detail="Unsupported file type.")

    file_data = await file.read()

    try:
        result = transform_image(
            file_data=file_data,
            file_ext=ext,
            room_type=room_type,
            style=style,
            colors=colors,
        )
    except Exception as e:
        # It's often good practice to log the error here
        print(f"Transformation Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    response = FileResponse(
        path=result["output_path"],
        media_type="image/jpeg",
        filename=f"{result['output_uid']}.jpg",
    )
    response.headers["input_image_id"] = result["input_uid"]
    response.headers["output_image_id"] = result["output_uid"]
    return response


@app.post("/detect-items")
async def detect_items_endpoint(file: UploadFile = File(...)):
    ext = file.filename.split(".")[-1].lower()
    if ext not in {"jpg", "jpeg", "png"}:
        raise HTTPException(status_code=400, detail="Unsupported file type.")

    file_data = await file.read()

    return detect_furniture_prices(file_data=file_data, file_ext=ext)