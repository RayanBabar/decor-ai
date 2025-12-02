import uuid
from io import BytesIO
from pathlib import Path

from PIL import Image
from google import genai
from google.genai.types import GenerateContentConfig, Modality

from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse
from typing import Annotated

from dotenv import load_dotenv
load_dotenv()

client = genai.Client()

UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

def transform_image(
    file_data: bytes,
    file_ext: str,
    room_type: str,
    style: str,
    colors: str,
) -> dict:
    """
    Transforms an interior room image to match a specified design style and color palette.

    Args:
        file_data: Raw bytes of the input image.
        file_ext: File extension (e.g., 'jpg', 'png').
        room_type: Type of room (e.g., 'living room', 'bedroom').
        style: Design style (e.g., 'modern minimalist', 'bohemian').
        colors: Comma-separated string of colors (e.g., 'navy blue, cream, gold').

    Returns:
        Dictionary with input/output UIDs and output path.
    """
    input_uid = str(uuid.uuid4())
    input_path = UPLOAD_DIR / f"{input_uid}.{file_ext}"

    with open(input_path, "wb") as f:
        f.write(file_data)

    output_uid = str(uuid.uuid4())
    output_path = OUTPUT_DIR / f"{output_uid}.jpg"

    # Construct a precise, structured prompt
    prompt = (
        f"Redesign this {room_type} photograph in the '{style}' interior design style, "
        f"using a color palette of: {colors}. "
        f"Preserve the original room layout, windows, doors, and perspective strictly. "
        f"Only update materials, textures, lighting, furniture placement(should align with room type and style), and colors to match the requested style and palette."
    )

    try:
        img = Image.open(input_path)
        response = client.models.generate_content(
            model="gemini-2.5-flash-image",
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
            raise RuntimeError("No image found in response")

        return {
            "input_uid": input_uid,
            "output_uid": output_uid,
            "output_path": output_path,
        }

    except Exception as e:
        raise RuntimeError(f"Image transformation failed: {e}")

app = FastAPI()

@app.post("/transform")
async def transform_endpoint(
    file: UploadFile = File(...),
    room_type: Annotated[str, Form(...)] = ...,
    style: Annotated[str, Form(...)] = ...,
    colors: Annotated[str, Form(...)] = ...,
):
    # Validate file extension
    ext = file.filename.split(".")[-1].lower()
    if ext not in {"jpg", "jpeg", "png"}:
        raise HTTPException(status_code=400, detail="Unsupported file type. Use JPG or PNG.")

    file_data = await file.read()

    try:
        result = transform_image(
            file_data=file_data,
            file_ext=ext,
            room_type=room_type,
            style=style,
            colors=colors
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transformation failed: {str(e)}")

    response = FileResponse(
        path=result["output_path"],
        media_type="image/jpeg",
        filename=f"{result['output_uid']}.jpg",
    )
    response.headers["input_image_id"] = result["input_uid"]
    response.headers["output_image_id"] = result["output_uid"]
    return response