"""
意圖節點資料模型

定義意圖樹的節點結構和相關操作。
"""

from pydantic import BaseModel, Field, ConfigDict
from typing import Optional
from enum import Enum


class NodeType(str, Enum):
    """節點類型"""
    TOPIC = "topic"
    INTENT = "intent"


class QueryType(str, Enum):
    """查詢類型"""
    POLICY = "Policy"
    PROCEDURE = "Procedure"
    INFO = "Info"


class DocSource(str, Enum):
    """文件來源"""
    REGULATION = "規章辦法"
    SOP = "SOP"
    FAQ = "FAQ"


class IntentNode(BaseModel):
    """意圖節點模型"""
    model_config = ConfigDict(use_enum_values=True)
    
    id: str = Field(..., description="唯一識別碼")
    name: str = Field(..., description="顯示名稱")
    type: NodeType = Field(..., description="節點類型")
    query_type: Optional[QueryType] = Field(default=None, description="查詢類型")
    doc_source: Optional[str] = Field(default=None, description="文件來源")
    prompt: Optional[str] = Field(default=None, description="節點專屬提示詞")
    keywords: list[str] = Field(default_factory=list, description="關鍵詞列表")
    sample_questions: list[str] = Field(default_factory=list, description="範例問句")
    related_intents: list[str] = Field(default_factory=list, description="相關意圖")
    children: list["IntentNode"] = Field(default_factory=list, description="子節點")


class IntentTree(BaseModel):
    """意圖樹模型"""
    version: str = Field(..., description="版本號")
    updated_at: str = Field(..., description="更新時間")
    global_prompt: Optional[str] = Field(default=None, description="全域提示詞")
    nodes: list[IntentNode] = Field(default_factory=list, description="根節點列表")

    def flatten_intents(self) -> dict[str, IntentNode]:
        """
        將樹狀結構攤平，只保留 type=intent 的節點
        
        Returns:
            dict: {intent_id: IntentNode}
        """
        result = {}
        
        def traverse(nodes: list[IntentNode]):
            for node in nodes:
                if node.type == NodeType.INTENT or node.type == "intent":
                    result[node.id] = node
                if node.children:
                    traverse(node.children)
        
        traverse(self.nodes)
        return result

    def get_node_by_id(self, node_id: str) -> Optional[IntentNode]:
        """根據 ID 取得節點"""
        all_nodes = self._flatten_all()
        return all_nodes.get(node_id)

    def _flatten_all(self) -> dict[str, IntentNode]:
        """攤平所有節點（包含 topic）"""
        result = {}
        
        def traverse(nodes: list[IntentNode]):
            for node in nodes:
                result[node.id] = node
                if node.children:
                    traverse(node.children)
        
        traverse(self.nodes)
        return result

    def get_intent_path(self, intent_id: str) -> str:
        """
        取得意圖的完整路徑
        
        Args:
            intent_id: 意圖 ID
            
        Returns:
            str: 路徑字串，如 "請假管理 > 特休假"
        """
        def find_path(nodes: list[IntentNode], target_id: str, current_path: list[str]) -> Optional[list[str]]:
            for node in nodes:
                new_path = current_path + [node.name]
                if node.id == target_id:
                    return new_path
                if node.children:
                    result = find_path(node.children, target_id, new_path)
                    if result:
                        return result
            return None
        
        path = find_path(self.nodes, intent_id, [])
        return " > ".join(path) if path else intent_id
