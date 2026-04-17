from typing import Any, List, Optional
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

class DetectResponse(BaseModel):
    detected_categories: List[int]
    result: Optional[str] = None
    image: Optional[str] = None