from typing import List, Optional
from pydantic import BaseModel

class DetectResponse(BaseModel):
    detected_categories: List[int]
    result: Optional[str] = None
