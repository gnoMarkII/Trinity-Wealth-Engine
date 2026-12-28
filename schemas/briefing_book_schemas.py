"""Shapes read from a Briefing Book note."""
from typing import Literal
from pydantic import BaseModel, Field


class NotebookLMPromptRecord(BaseModel):
    prompt_id: str = Field(description="e.g. P01, P02")
    prompt_type: Literal["BLIND_SPOT", "SOCRATIC", "FEYNMAN", "RESEARCH"] = Field(description="ประเภท Prompt")
    question_or_prompt: str = Field(description="ข้อความคำถามหรือ Prompt")
    expected_output_format: str = Field(description="รูปแบบคำตอบที่คาดหวัง")
