# backend/api/routes/content.py

from fastapi import APIRouter, HTTPException
from typing import List, Optional
from pydantic import BaseModel
from datetime import datetime

router = APIRouter()

# Pydantic models
class ContentBase(BaseModel):
    title: str
    description: str
    content_type: str  # video, article, quiz, etc.
    difficulty_level: str
    tags: List[str]
    url: Optional[str] = None

class ContentCreate(ContentBase):
    pass

class Content(ContentBase):
    id: int
    created_at: datetime
    updated_at: datetime
    views: int = 0
    rating: float = 0.0

    class Config:
        orm_mode = True

class ContentRecommendation(BaseModel):
    content_id: int
    title: str
    description: str
    relevance_score: float
    reason: str

# Mock database
content_db = {}
content_id_counter = 1

@router.post("/", response_model=Content)
async def create_content(content: ContentCreate):
    global content_id_counter
    content_id = content_id_counter
    content_id_counter += 1
    
    now = datetime.utcnow()
    db_content = Content(
        id=content_id,
        created_at=now,
        updated_at=now,
        **content.dict()
    )
    content_db[content_id] = db_content
    return db_content

@router.get("/", response_model=List[Content])
async def get_contents(
    skip: int = 0,
    limit: int = 100,
    content_type: Optional[str] = None,
    difficulty_level: Optional[str] = None
):
    contents = list(content_db.values())
    
    if content_type:
        contents = [c for c in contents if c.content_type == content_type]
    if difficulty_level:
        contents = [c for c in contents if c.difficulty_level == difficulty_level]
    
    return contents[skip : skip + limit]

@router.get("/{content_id}", response_model=Content)
async def get_content(content_id: int):
    if content_id not in content_db:
        raise HTTPException(status_code=404, detail="Content not found")
    return content_db[content_id]

@router.put("/{content_id}", response_model=Content)
async def update_content(content_id: int, content: ContentCreate):
    if content_id not in content_db:
        raise HTTPException(status_code=404, detail="Content not found")
    
    db_content = content_db[content_id]
    update_data = content.dict(exclude_unset=True)
    for field, value in update_data.items():
        setattr(db_content, field, value)
    db_content.updated_at = datetime.utcnow()
    
    return db_content

@router.delete("/{content_id}")
async def delete_content(content_id: int):
    if content_id not in content_db:
        raise HTTPException(status_code=404, detail="Content not found")
    del content_db[content_id]
    return {"message": "Content deleted successfully"}

@router.get("/recommendations/{student_id}", response_model=List[ContentRecommendation])
async def get_content_recommendations(student_id: int, limit: int = 5):
    # Mock recommendation logic
    # In a real application, this would use the AI model to generate recommendations
    recommendations = []
    for content_id, content in content_db.items():
        if len(recommendations) >= limit:
            break
        recommendations.append(
            ContentRecommendation(
                content_id=content_id,
                title=content.title,
                description=content.description,
                relevance_score=0.8,  # Mock score
                reason="Based on student's learning style and interests"
            )
        )
    return recommendations 