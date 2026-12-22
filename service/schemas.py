"""Request and response models for the recommendation API."""

from pydantic import BaseModel, Field


class ScoredItem(BaseModel):
    item_id: str
    name: str = ""
    category: str = ""
    score: float


class ModelInfo(BaseModel):
    model: str
    source: str
    trained_at: str
    train_cutoff: str
    users: int
    items: int


class Health(BaseModel):
    status: str = Field(examples=["ok"])
    model: ModelInfo


class Recommendations(BaseModel):
    user_id: str
    known_user: bool = Field(description="False means the popularity fallback was used")
    items: list[ScoredItem]


class SimilarItems(BaseModel):
    item_id: str
    strategy: str = Field(examples=["collaborative", "category_fallback"])
    items: list[ScoredItem]
