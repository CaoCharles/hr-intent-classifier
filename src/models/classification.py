"""
分類結果資料模型

定義意圖分類的輸出結構。
"""

from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum


class QueryType(str, Enum):
    """查詢類型"""
    POLICY = "Policy"
    PROCEDURE = "Procedure"
    INFO = "Info"


class IntentClassification(BaseModel):
    """意圖分類結果"""
    intent_id: str = Field(
        ..., 
        description="匹配的意圖節點 ID"
    )
    intent_name: str = Field(
        ..., 
        description="意圖名稱"
    )
    query_type: Optional[QueryType] = Field(
        default=None, 
        description="查詢類型：Policy/Procedure/Info"
    )
    confidence: float = Field(
        ..., 
        ge=0.0, 
        le=1.0, 
        description="信心分數 0.0-1.0"
    )
    reasoning: str = Field(
        ..., 
        max_length=100, 
        description="分類理由（簡短說明）"
    )
    secondary_intents: list[str] = Field(
        default_factory=list, 
        description="次要相關意圖 ID 列表"
    )
    clarification_needed: Optional[str] = Field(
        default=None, 
        description="如需澄清，說明需要什麼資訊"
    )

    def is_valid_intent(self) -> bool:
        """判斷是否為有效意圖（非系統保留）"""
        system_intents = {"chitchat", "out_of_scope", "unclear", "unknown"}
        return self.intent_id not in system_intents

    def needs_clarification(self) -> bool:
        """判斷是否需要澄清"""
        return self.clarification_needed is not None
