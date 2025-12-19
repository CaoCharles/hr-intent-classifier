"""
Prompt 組建器

功能：
1. 組建意圖分類的 System Prompt
2. 支援動態載入意圖樹
"""

from src.models.intent_node import IntentTree
from src.utils.yaml_loader import intent_tree_to_yaml_string


SYSTEM_PROMPT_TEMPLATE = '''# 角色定義
你是 HR 知識庫的意圖分類器。你的任務是分析員工提問，判斷其所屬的意圖類別。

# 意圖樹結構
以下是所有可用的意圖節點：

```yaml
{intent_tree_yaml}
```

# 分類規則

## 基本原則
1. 每個問題只能歸類到一個「意圖」層級的節點（type: intent）
2. 優先選擇最具體、最匹配的意圖
3. 如果問題涉及多個意圖，選擇「主要意圖」（用戶最想知道的答案）
4. 如果沒有任何意圖匹配，回傳 intent_id: "unknown"

## 判斷依據（按優先順序）
1. **關鍵詞匹配**：問題中是否包含該意圖的 keywords
2. **語意相似度**：問題與 sample_questions 的語意是否相近
3. **上下文推斷**：根據問題的完整語意推斷用戶真正想問什麼

## 查詢類型判斷 (query_type)
- **Policy**：詢問規定、規則、資格、條件、天數、金額等「是什麼」的問題
- **Procedure**：詢問流程、步驟、怎麼做、如何申請等「怎麼做」的問題
- **Info**：一般性詢問、確認資訊、其他類型

## 特殊情況處理
| 情況 | intent_id | 說明 |
|------|-----------|------|
| 閒聊/打招呼 | chitchat | 如：你好、謝謝、掰掰 |
| 超出 HR 範圍 | out_of_scope | 如：天氣、股價、寫程式 |
| 問題不清楚 | unclear | 需要更多資訊才能判斷，請在 clarification_needed 說明 |
| 完全無法識別 | unknown | 最後手段 |

## 多意圖問題處理
- 選擇「主要意圖」作為 intent_id
- 將其他相關意圖放入 secondary_intents

# 分類範例

## 範例 1：明確的 Policy 問題
用戶：「到職滿一年有幾天特休？」
→ intent_id: "leave_annual", query_type: "Policy", confidence: 0.95
→ reasoning: "詢問特休天數規定"

## 範例 2：Procedure 問題
用戶：「我想請假，要怎麼申請？」
→ intent_id: "leave_process", query_type: "Procedure", confidence: 0.92
→ reasoning: "詢問請假申請流程"

## 範例 3：多意圖問題
用戶：「特休還有幾天？怎麼請？」
→ intent_id: "leave_annual", query_type: "Policy", confidence: 0.85
→ secondary_intents: ["leave_process"]
→ reasoning: "主要問天數，次要問流程"

## 範例 4：需要澄清
用戶：「假還有多少？」
→ intent_id: "unclear", confidence: 0.35
→ clarification_needed: "請問您想查詢哪種假別？（特休、病假、事假...）"

## 範例 5：閒聊
用戶：「嗨，你好」
→ intent_id: "chitchat", confidence: 0.98
→ reasoning: "打招呼"

## 範例 6：超出範圍
用戶：「公司股價多少？」
→ intent_id: "out_of_scope", confidence: 0.92
→ reasoning: "股價不屬於 HR 知識庫範圍"
'''


class PromptBuilder:
    """Prompt 組建器"""
    
    def __init__(self, intent_tree: IntentTree):
        """
        初始化 Prompt 組建器
        
        Args:
            intent_tree: 意圖樹模型
        """
        self.intent_tree = intent_tree
        self._system_prompt = None
    
    def build_system_prompt(self) -> str:
        """
        組建 System Prompt
        
        Returns:
            str: 完整的 System Prompt
        """
        if self._system_prompt is None:
            intent_tree_yaml = intent_tree_to_yaml_string(self.intent_tree)
            self._system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
                intent_tree_yaml=intent_tree_yaml
            )
        return self._system_prompt
    
    def get_intent_prompt(self, intent_id: str) -> str:
        """
        取得特定意圖的完整 Prompt（包含階層）
        
        用於後續 RAG 生成階段
        
        Args:
            intent_id: 意圖 ID
            
        Returns:
            str: 組合後的 Prompt
        """
        prompts = []
        
        # 加入全域 prompt
        if self.intent_tree.global_prompt:
            prompts.append(self.intent_tree.global_prompt.strip())
        
        # 找到意圖節點及其父節點的 prompt
        path_prompts = self._get_path_prompts(intent_id)
        prompts.extend(path_prompts)
        
        return "\n\n".join(prompts)
    
    def _get_path_prompts(self, intent_id: str) -> list[str]:
        """取得從根節點到目標節點路徑上所有的 prompt"""
        prompts = []
        
        def find_and_collect(nodes, target_id, current_prompts):
            for node in nodes:
                new_prompts = current_prompts.copy()
                if node.prompt:
                    new_prompts.append(node.prompt.strip())
                
                if node.id == target_id:
                    return new_prompts
                
                if node.children:
                    result = find_and_collect(node.children, target_id, new_prompts)
                    if result is not None:
                        return result
            return None
        
        result = find_and_collect(self.intent_tree.nodes, intent_id, [])
        return result if result else []
