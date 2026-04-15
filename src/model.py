from typing import List, Literal
from pydantic import BaseModel

class DetectResponse(BaseModel):
    detected_categories: List[Literal["person", "cat", "dog", "car"]]
