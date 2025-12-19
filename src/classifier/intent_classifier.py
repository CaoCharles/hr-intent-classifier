"""
意圖分類器

功能：
1. 使用 LLM 進行意圖分類
2. 回傳結構化分類結果
"""

import instructor
from openai import OpenAI
from typing import Optional
from pathlib import Path

from src.models.intent_node import IntentTree
from src.models.classification import IntentClassification
from src.classifier.prompt_builder import PromptBuilder
from src.utils.yaml_loader import load_intent_tree


class IntentClassifier:
    """意圖分類器"""
    
    def __init__(
        self,
        intent_tree: IntentTree | str | Path,
        model: str = "gpt-4o-mini",
        temperature: float = 0.1,
        api_key: Optional[str] = None
    ):
        """
        初始化分類器
        
        Args:
            intent_tree: IntentTree 物件，或 YAML 檔案路徑
            model: OpenAI 模型名稱
            temperature: 生成溫度（建議 0.1 以確保穩定性）
            api_key: OpenAI API Key（可選，預設從環境變數讀取）
        """
        # 載入意圖樹
        if isinstance(intent_tree, (str, Path)):
            self.intent_tree = load_intent_tree(intent_tree)
        else:
            self.intent_tree = intent_tree
        
        # 初始化 LLM client
        client_kwargs = {}
        if api_key:
            client_kwargs["api_key"] = api_key
        
        self.client = instructor.from_openai(OpenAI(**client_kwargs))
        self.model = model
        self.temperature = temperature
        
        # 初始化 Prompt Builder
        self.prompt_builder = PromptBuilder(self.intent_tree)
        self._system_prompt = self.prompt_builder.build_system_prompt()
    
    def classify(self, query: str) -> IntentClassification:
        """
        分類單一問題
        
        Args:
            query: 用戶問題
            
        Returns:
            IntentClassification: 分類結果
        """
        result = self.client.chat.completions.create(
            model=self.model,
            response_model=IntentClassification,
            messages=[
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": query}
            ],
            temperature=self.temperature
        )
        return result
    
    def classify_batch(self, queries: list[str]) -> list[IntentClassification]:
        """
        批次分類多個問題
        
        Args:
            queries: 問題列表
            
        Returns:
            list[IntentClassification]: 分類結果列表
        """
        return [self.classify(q) for q in queries]
    
    def classify_with_context(
        self, 
        query: str, 
        conversation_history: list[dict] = None
    ) -> IntentClassification:
        """
        帶有對話歷史的分類（用於多輪對話場景）
        
        Args:
            query: 當前問題
            conversation_history: 對話歷史，格式為 [{"role": "user/assistant", "content": "..."}]
            
        Returns:
            IntentClassification: 分類結果
        """
        messages = [{"role": "system", "content": self._system_prompt}]
        
        if conversation_history:
            messages.extend(conversation_history)
        
        messages.append({"role": "user", "content": query})
        
        result = self.client.chat.completions.create(
            model=self.model,
            response_model=IntentClassification,
            messages=messages,
            temperature=self.temperature
        )
        return result
    
    def get_intent_details(self, intent_id: str) -> dict:
        """
        取得意圖的詳細資訊（用於後續 RAG）
        
        Args:
            intent_id: 意圖 ID
            
        Returns:
            dict: 包含 prompt、doc_source、path 等資訊
        """
        node = self.intent_tree.get_node_by_id(intent_id)
        
        if not node:
            return {
                "intent_id": intent_id,
                "found": False
            }
        
        return {
            "intent_id": intent_id,
            "found": True,
            "name": node.name,
            "query_type": node.query_type,
            "doc_source": node.doc_source,
            "keywords": node.keywords,
            "related_intents": node.related_intents,
            "prompt": self.prompt_builder.get_intent_prompt(intent_id),
            "path": self.intent_tree.get_intent_path(intent_id)
        }
