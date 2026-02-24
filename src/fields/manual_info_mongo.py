from pydantic import BaseModel, Field


class ManualInfo(BaseModel):
    unique_id: str = Field(description="唯一标识符")
    metadata: dict = Field(description="储存文档的 meta 信息")
    page_content: str | None = Field(description="文档分片的内容")
