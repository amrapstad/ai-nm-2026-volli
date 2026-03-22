from pydantic import BaseModel, Field
from typing import List, Optional

class FileAttachment(BaseModel):
    filename: str
    content_base64: str
    mime_type: str

class TripletexCredentials(BaseModel):
    base_url: str
    session_token: str

class SolveRequest(BaseModel):
    prompt: str
    files: Optional[List[FileAttachment]] = Field(default_factory=list)
    tripletex_credentials: TripletexCredentials

class SolveResponse(BaseModel):
    status: str = "completed"
