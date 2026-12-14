from pydantic import BaseModel, Field
from typing import Literal


class EvidenceField(BaseModel):
    value: bool | None
    evidence: str | None


class ReferenceItem(BaseModel):
    id: str
    type: Literal[
        "US_UTILITY", "US_DESIGN", "FOREIGN_PATENT", "PRODUCT", "NPL", "OTHER"
    ]


class ReferenceField(BaseModel):
    primary: list[ReferenceItem]
    secondary: list[ReferenceItem]


class AnswerFormat(BaseModel):
    is_103: bool
    # has_primary_secondary: EvidenceField | None = Field(default=None)
    has_primary_secondary: bool
    reference_id: ReferenceField | None = Field(default=None)
    # difference_covered_by_secondary: EvidenceField | None = Field(default=None)
    difference_covered_by_secondary: bool


class AnswerFormat102(BaseModel):
    is_102: bool
    reference_id: list[ReferenceItem] | None = Field(default=None)


def get_answer_format_102_schema():
    return AnswerFormat102.model_json_schema()
