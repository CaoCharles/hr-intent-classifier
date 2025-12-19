# HR 知識庫意圖偵測系統 - 開發規格書

## 1. 專案概述

### 1.1 目標
建立一個基於 LLM 的意圖分類器，用於 HR 知識庫智能助手。系統讀取 YAML 格式的意圖決策樹，分析員工提問並回傳結構化的分類結果。

### 1.2 技術棧
- Python 3.11+ (uv 虛擬環境)
- OpenAI API（GPT-4o-mini）
- Pydantic v2（資料驗證與結構化輸出）
- Instructor（LLM 結構化輸出）
- PyYAML（YAML 解析）
- pytest（測試）

### 1.3 核心功能
1. 載入 YAML 格式的意圖樹
2. 分析用戶問題，判斷所屬意圖
3. 回傳結構化分類結果（intent_id, query_type, confidence 等）
4. 處理特殊情況（閒聊、超出範圍、需澄清）

---

## 2. 專案結構

```
intent_classifier/
├── pyproject.toml              # 專案配置與依賴
├── README.md                   # 使用說明
├── config/
│   └── settings.py             # 配置管理
├── data/
│   └── intent_tree.yaml        # 意圖樹定義檔（範例）
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── intent_node.py      # 意圖節點資料模型
│   │   └── classification.py   # 分類結果資料模型
│   ├── classifier/
│   │   ├── __init__.py
│   │   ├── prompt_builder.py   # Prompt 組建器
│   │   └── intent_classifier.py # 主分類器
│   └── utils/
│       ├── __init__.py
│       └── yaml_loader.py      # YAML 載入工具
├── tests/
│   ├── __init__.py
│   ├── test_classifier.py      # 分類器測試
│   ├── test_yaml_loader.py     # YAML 載入測試
│   └── fixtures/
│       └── test_intent_tree.yaml
└── examples/
    └── basic_usage.py          # 使用範例
```

---

## 3. 資料格式規格

### 3.1 意圖樹 YAML 格式 (`intent_tree.yaml`)

```yaml
# 意圖樹定義檔
# version: 檔案版本
# updated_at: 最後更新時間
# global_prompt: 全域系統提示詞（可選）
# nodes: 意圖節點列表

version: "1.0"
updated_at: "2025-12-19T10:00:00Z"
global_prompt: |
  你是ＸＸ公司 HR 智能助手，負責回答員工關於人事規章、福利制度、請假流程等問題。
  請以專業、友善的態度回答問題。

nodes:
  # ===== 請假管理 =====
  - id: leave
    name: 請假管理
    type: topic
    prompt: |
      回答請假相關問題時，請先確認假別類型，再說明對應規定。
    children:
      - id: leave_annual
        name: 特休假
        type: intent
        query_type: Policy
        doc_source: 規章辦法
        prompt: |
          說明特休假規定時，請包含：
          1. 年資對應天數
          2. 使用期限
          3. 未休完處理方式
        keywords:
          - 特休
          - 年假
          - 休假天數
          - annual leave
          - 特別休假
        sample_questions:
          - 我的特休還有幾天？
          - 特休沒休完會怎樣？
          - 到職多久有特休？
          - 年假可以換錢嗎？
          - 特休可以保留到明年嗎？
        related_intents:
          - leave_process

      - id: leave_sick
        name: 病假
        type: intent
        query_type: Policy
        doc_source: 規章辦法
        prompt: |
          說明病假規定時，請包含：
          1. 病假天數上限
          2. 是否需要證明文件
          3. 薪資計算方式
        keywords:
          - 病假
          - 生病
          - 看醫生
          - 就醫
          - 身體不舒服
        sample_questions:
          - 病假需要診斷證明嗎？
          - 病假有幾天？
          - 病假扣薪嗎？
          - 感冒可以請病假嗎？
        related_intents:
          - leave_process

      - id: leave_personal
        name: 事假
        type: intent
        query_type: Policy
        doc_source: 規章辦法
        keywords:
          - 事假
          - 私事
          - 家裡有事
        sample_questions:
          - 事假扣薪嗎？
          - 事假一年有幾天？
        related_intents:
          - leave_process

      - id: leave_process
        name: 請假流程
        type: intent
        query_type: Procedure
        doc_source: SOP
        prompt: |
          說明請假流程時，請以步驟方式呈現，標注：
          1. 系統操作路徑
          2. 簽核層級
          3. 需提前申請的天數
        keywords:
          - 請假
          - 申請
          - 怎麼請
          - 簽核
          - 請假單
          - 審核
        sample_questions:
          - 怎麼請假？
          - 請假要提前幾天？
          - 請假單在哪裡填？
          - 請假流程是什麼？
          - 主管還沒簽核怎麼辦？
        related_intents:
          - leave_annual
          - leave_sick
          - leave_personal

  # ===== 薪酬福利 =====
  - id: salary
    name: 薪酬福利
    type: topic
    prompt: |
      回答薪酬相關問題時，請注意保密原則，僅說明制度規定，不透露具體金額計算細節。
    children:
      - id: salary_bonus
        name: 年終獎金
        type: intent
        query_type: Policy
        doc_source: 規章辦法
        keywords:
          - 年終
          - 獎金
          - bonus
          - 考績
          - 績效獎金
        sample_questions:
          - 年終幾個月？
          - 年終怎麼算？
          - 什麼時候發年終？
          - 年終跟考績有關嗎？
        related_intents: []

      - id: salary_payslip
        name: 薪資單查詢
        type: intent
        query_type: Procedure
        doc_source: SOP
        keywords:
          - 薪資單
          - 薪水
          - 扣款
          - 明細
          - 薪資條
        sample_questions:
          - 薪資單在哪看？
          - 這個月薪水怎麼算的？
          - 為什麼薪水被扣錢？
          - 怎麼查薪資明細？
        related_intents: []

      - id: salary_insurance
        name: 勞健保
        type: intent
        query_type: Info
        doc_source: 規章辦法
        keywords:
          - 勞保
          - 健保
          - 保險
          - 投保
          - 勞健保
        sample_questions:
          - 勞健保怎麼算？
          - 投保薪資是多少？
          - 健保費多少？
        related_intents: []

  # ===== 考勤管理 =====
  - id: attendance
    name: 考勤管理
    type: topic
    children:
      - id: attendance_clock
        name: 打卡規定
        type: intent
        query_type: Policy
        doc_source: 規章辦法
        keywords:
          - 打卡
          - 上班
          - 下班
          - 遲到
          - 簽到
        sample_questions:
          - 幾點要打卡？
          - 忘記打卡怎麼辦？
          - 遲到會怎樣？
        related_intents:
          - attendance_overtime

      - id: attendance_overtime
        name: 加班規定
        type: intent
        query_type: Policy
        doc_source: 規章辦法
        keywords:
          - 加班
          - 加班費
          - 補休
          - overtime
        sample_questions:
          - 加班怎麼算？
          - 加班可以換補休嗎？
          - 加班費怎麼計算？
          - 加班要事先申請嗎？
        related_intents: []

  # ===== 特殊意圖（系統保留）=====
  - id: _system
    name: 系統保留
    type: topic
    children:
      - id: chitchat
        name: 閒聊
        type: intent
        query_type: null
        keywords:
          - 你好
          - 嗨
          - hello
          - 謝謝
          - 掰掰
        sample_questions:
          - 你好
          - 嗨
          - 謝謝你
          - 掰掰

      - id: out_of_scope
        name: 超出範圍
        type: intent
        query_type: null
        keywords: []
        sample_questions:
          - 今天天氣如何？
          - 公司股價多少？
          - 幫我寫程式

      - id: unclear
        name: 問題不明確
        type: intent
        query_type: null
        keywords: []
        sample_questions:
          - 假還有多少？
          - 那個怎麼用？
          - 可以嗎？

      - id: unknown
        name: 無法識別
        type: intent
        query_type: null
        keywords: []
        sample_questions: []
```

### 3.2 節點欄位說明

| 欄位 | 類型 | 必填 | 說明 |
|------|------|------|------|
| `id` | string | ✅ | 唯一識別碼，使用 snake_case |
| `name` | string | ✅ | 顯示名稱 |
| `type` | enum | ✅ | 節點類型：`topic` / `intent` |
| `query_type` | enum | ❌ | 查詢類型：`Policy` / `Procedure` / `Info` / `null` |
| `doc_source` | string | ❌ | 文件來源：`規章辦法` / `SOP` / `FAQ` |
| `prompt` | string | ❌ | 該節點專屬的提示詞 |
| `keywords` | list[string] | ❌ | 關鍵詞列表（用於匹配） |
| `sample_questions` | list[string] | ❌ | 範例問句（用於 few-shot） |
| `related_intents` | list[string] | ❌ | 相關意圖 ID 列表 |
| `children` | list[node] | ❌ | 子節點列表 |

---

## 4. 資料模型規格

### 4.1 意圖節點模型 (`src/models/intent_node.py`)

```python
from pydantic import BaseModel, Field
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

    class Config:
        use_enum_values = True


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
                if node.type == NodeType.INTENT:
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
```

### 4.2 分類結果模型 (`src/models/classification.py`)

```python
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
```

---

## 5. 核心模組規格

### 5.1 YAML 載入器 (`src/utils/yaml_loader.py`)

```python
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
```

### 5.2 Prompt 組建器 (`src/classifier/prompt_builder.py`)

```python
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
```

### 5.3 意圖分類器 (`src/classifier/intent_classifier.py`)

```python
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
```

---

## 6. 配置管理 (`config/settings.py`)

```python
"""
配置管理

使用 pydantic-settings 管理環境變數
"""

from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """應用程式設定"""
    
    # OpenAI
    openai_api_key: Optional[str] = None
    openai_model: str = "gpt-4o-mini"
    openai_temperature: float = 0.1
    
    # 意圖樹
    intent_tree_path: str = "data/intent_tree.yaml"
    
    # 日誌
    log_level: str = "INFO"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
```

---

## 7. 使用範例 (`examples/basic_usage.py`)

```python
"""
基本使用範例
"""

from src.classifier.intent_classifier import IntentClassifier


def main():
    # 初始化分類器
    classifier = IntentClassifier("data/intent_tree.yaml")
    
    # 測試問題
    test_queries = [
        "我的特休還有幾天？",
        "怎麼請假？",
        "年終獎金什麼時候發？",
        "病假需要證明嗎？",
        "嗨你好",
        "假還有多少",
        "公司股價多少？",
        "加班可以換補休嗎？",
        "薪資單在哪看？",
        "特休沒休完可以換錢嗎？還是會歸零？",
    ]
    
    print("=" * 60)
    print("HR 知識庫意圖分類測試")
    print("=" * 60)
    
    for query in test_queries:
        result = classifier.classify(query)
        
        print(f"\n問題：{query}")
        print(f"├─ 意圖：{result.intent_name} ({result.intent_id})")
        print(f"├─ 類型：{result.query_type or 'N/A'}")
        print(f"├─ 信心：{result.confidence:.2f}")
        print(f"├─ 理由：{result.reasoning}")
        
        if result.secondary_intents:
            print(f"├─ 次要意圖：{', '.join(result.secondary_intents)}")
        
        if result.clarification_needed:
            print(f"└─ 需澄清：{result.clarification_needed}")
        else:
            # 取得意圖詳細資訊
            details = classifier.get_intent_details(result.intent_id)
            if details.get("found"):
                print(f"└─ 路徑：{details['path']}")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
```

---

## 8. 測試規格 (`tests/test_classifier.py`)

```python
"""
意圖分類器測試
"""

import pytest
from src.classifier.intent_classifier import IntentClassifier
from src.models.classification import IntentClassification


@pytest.fixture
def classifier():
    """建立測試用分類器"""
    return IntentClassifier("tests/fixtures/test_intent_tree.yaml")


class TestIntentClassification:
    """意圖分類測試"""
    
    # ===== Policy 類型測試 =====
    
    @pytest.mark.parametrize("query,expected_intent", [
        ("我的特休還有幾天？", "leave_annual"),
        ("到職一年有幾天年假？", "leave_annual"),
        ("特休沒休完會怎樣？", "leave_annual"),
        ("病假有幾天？", "leave_sick"),
        ("病假扣薪嗎？", "leave_sick"),
        ("年終幾個月？", "salary_bonus"),
        ("加班費怎麼算？", "attendance_overtime"),
    ])
    def test_policy_classification(self, classifier, query, expected_intent):
        """測試 Policy 類型問題分類"""
        result = classifier.classify(query)
        assert result.intent_id == expected_intent
        assert result.query_type == "Policy"
        assert result.confidence >= 0.8
    
    # ===== Procedure 類型測試 =====
    
    @pytest.mark.parametrize("query,expected_intent", [
        ("怎麼請假？", "leave_process"),
        ("請假流程是什麼？", "leave_process"),
        ("請假單在哪裡填？", "leave_process"),
        ("薪資單在哪看？", "salary_payslip"),
        ("怎麼查薪資明細？", "salary_payslip"),
    ])
    def test_procedure_classification(self, classifier, query, expected_intent):
        """測試 Procedure 類型問題分類"""
        result = classifier.classify(query)
        assert result.intent_id == expected_intent
        assert result.query_type == "Procedure"
        assert result.confidence >= 0.8
    
    # ===== 特殊情況測試 =====
    
    @pytest.mark.parametrize("query", [
        "你好",
        "嗨",
        "謝謝",
        "掰掰",
    ])
    def test_chitchat_classification(self, classifier, query):
        """測試閒聊分類"""
        result = classifier.classify(query)
        assert result.intent_id == "chitchat"
        assert result.confidence >= 0.9
    
    @pytest.mark.parametrize("query", [
        "今天天氣如何？",
        "公司股價多少？",
        "幫我寫一段 Python 程式",
    ])
    def test_out_of_scope_classification(self, classifier, query):
        """測試超出範圍分類"""
        result = classifier.classify(query)
        assert result.intent_id == "out_of_scope"
    
    @pytest.mark.parametrize("query", [
        "假還有多少？",
        "那個怎麼用？",
    ])
    def test_unclear_classification(self, classifier, query):
        """測試需澄清分類"""
        result = classifier.classify(query)
        assert result.intent_id == "unclear"
        assert result.clarification_needed is not None
    
    # ===== 多意圖測試 =====
    
    def test_multi_intent_classification(self, classifier):
        """測試多意圖問題"""
        result = classifier.classify("特休還有幾天？怎麼請？")
        
        # 主要意圖應為特休假（詢問天數）
        assert result.intent_id == "leave_annual"
        # 次要意圖應包含請假流程
        assert "leave_process" in result.secondary_intents
    
    # ===== 信心分數測試 =====
    
    def test_confidence_score_range(self, classifier):
        """測試信心分數範圍"""
        result = classifier.classify("特休假規定")
        assert 0.0 <= result.confidence <= 1.0
    
    # ===== 輔助方法測試 =====
    
    def test_is_valid_intent(self, classifier):
        """測試 is_valid_intent 方法"""
        result1 = classifier.classify("特休幾天？")
        assert result1.is_valid_intent() is True
        
        result2 = classifier.classify("你好")
        assert result2.is_valid_intent() is False
    
    def test_get_intent_details(self, classifier):
        """測試取得意圖詳細資訊"""
        details = classifier.get_intent_details("leave_annual")
        
        assert details["found"] is True
        assert details["name"] == "特休假"
        assert details["query_type"] == "Policy"
        assert "特休" in details["keywords"]
        assert "請假管理" in details["path"]


class TestIntentTree:
    """意圖樹測試"""
    
    def test_flatten_intents(self, classifier):
        """測試攤平意圖"""
        intents = classifier.intent_tree.flatten_intents()
        
        assert "leave_annual" in intents
        assert "leave_process" in intents
        assert "salary_bonus" in intents
        
        # topic 不應該出現
        assert "leave" not in intents
        assert "salary" not in intents
    
    def test_get_intent_path(self, classifier):
        """測試取得意圖路徑"""
        path = classifier.intent_tree.get_intent_path("leave_annual")
        assert path == "請假管理 > 特休假"
        
        path = classifier.intent_tree.get_intent_path("salary_bonus")
        assert path == "薪酬福利 > 年終獎金"
```

---

## 9. pyproject.toml

```toml
[project]
name = "hr-intent-classifier"
version = "0.1.0"
description = "HR Knowledge Base Intent Classifier"
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
    "openai>=1.0.0",
    "instructor>=1.0.0",
    "pydantic>=2.0.0",
    "pydantic-settings>=2.0.0",
    "pyyaml>=6.0.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=7.0.0",
    "pytest-asyncio>=0.21.0",
    "black>=23.0.0",
    "ruff>=0.1.0",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.black]
line-length = 100
target-version = ["py311"]

[tool.pytest.ini_options]
testpaths = ["tests"]
python_files = ["test_*.py"]
```

---

## 10. 開發檢查清單

### Phase 1: 基礎建置
- [ ] 建立專案結構
- [ ] 安裝依賴套件
- [ ] 實作 `IntentNode` 和 `IntentTree` 模型
- [ ] 實作 `IntentClassification` 模型
- [ ] 實作 YAML 載入器

### Phase 2: 核心功能
- [ ] 實作 `PromptBuilder`
- [ ] 實作 `IntentClassifier`
- [ ] 建立範例意圖樹 YAML
- [ ] 完成基本使用範例

### Phase 3: 測試與優化
- [ ] 撰寫單元測試
- [ ] 測試各種邊界情況
- [ ] 調整 Prompt 優化分類準確度
- [ ] 效能測試（回應時間）

### Phase 4: 整合準備
- [ ] 匯出 `get_intent_details()` 供 RAG 使用
- [ ] 文件化 API 介面
- [ ] 準備與 IntentTreeEditor 整合

---

## 11. 注意事項

1. **API Key 安全**：使用環境變數或 `.env` 檔案管理 API Key，勿寫死在程式碼中

2. **Prompt 長度**：意圖樹過大時，YAML 字串可能超過 token 限制，需實作分頁或摘要機制

3. **錯誤處理**：LLM 可能回傳非預期格式，需有 fallback 機制

4. **快取考量**：System Prompt 可快取，避免每次請求都重新組建

5. **多語言支援**：目前僅支援繁體中文，如需支援其他語言，需調整 Prompt 和範例