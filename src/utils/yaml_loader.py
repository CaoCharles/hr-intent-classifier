"""
YAML 載入工具

功能：
1. 載入並驗證意圖樹 YAML 檔案
2. 轉換為 Pydantic 模型
"""

import yaml
from pathlib import Path
from src.models.intent_node import IntentTree


def load_intent_tree(file_path: str | Path) -> IntentTree:
    """
    載入意圖樹 YAML 檔案
    
    Args:
        file_path: YAML 檔案路徑
        
    Returns:
        IntentTree: 意圖樹模型
        
    Raises:
        FileNotFoundError: 檔案不存在
        yaml.YAMLError: YAML 格式錯誤
        ValidationError: 資料驗證失敗
    """
    path = Path(file_path)
    
    if not path.exists():
        raise FileNotFoundError(f"Intent tree file not found: {path}")
    
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    
    return IntentTree(**data)


def intent_tree_to_yaml_string(tree: IntentTree, include_prompts: bool = False) -> str:
    """
    將意圖樹轉換為簡潔的 YAML 字串（供 LLM Prompt 使用）
    
    Args:
        tree: 意圖樹模型
        include_prompts: 是否包含 prompt 欄位
        
    Returns:
        str: YAML 格式字串
    """
    def process_node(node) -> dict:
        result = {
            "id": node.id,
            "name": node.name,
            "type": node.type,
        }
        
        if node.type == "intent":
            if node.query_type:
                result["query_type"] = node.query_type
            if node.keywords:
                result["keywords"] = node.keywords
            if node.sample_questions:
                # 限制範例問句數量，避免 prompt 過長
                result["sample_questions"] = node.sample_questions[:5]
            if include_prompts and node.prompt:
                result["prompt"] = node.prompt
        
        if node.children:
            result["children"] = [process_node(c) for c in node.children]
        
        return result
    
    processed = [process_node(n) for n in tree.nodes]
    return yaml.dump(processed, allow_unicode=True, default_flow_style=False, sort_keys=False)
