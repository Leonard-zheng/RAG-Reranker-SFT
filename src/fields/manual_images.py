from typing import Optional
from pathlib import Path
from pydantic import BaseModel, Field


class ManualImages(BaseModel):
    # 页码、路径、图标
    page: Optional[int] = Field(ge=0, description="页码从 1 开始")
    image_path: Optional[str] = Field(default=None,description="图片存储路径")
    title: Optional[str] = Field(description="标题内容，多个区块用换行符连接")
