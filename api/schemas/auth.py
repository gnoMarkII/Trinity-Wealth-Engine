"""Authentication request/response Pydantic DTOs."""
from pydantic import BaseModel


class LoginRequest(BaseModel):
    password: str
