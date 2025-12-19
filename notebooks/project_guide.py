"""
🎓 HR 意圖分類器 - 專案程式結構說明

本檔案提供專案的程式結構與核心函數說明，可在 Jupyter Notebook 中匯入使用。
"""

PROJECT_STRUCTURE = """
📁 intent_classifier/
├── 📁 src/                          # 主程式目錄
│   ├── 📁 models/                   # 資料模型
│   │   ├── intent_node.py          # 意圖節點模型
│   │   └── classification.py       # 分類結果模型
│   ├── 📁 classifier/               # 分類器核心
│   │   ├── intent_classifier.py    # 主要分類器
│   │   └── prompt_builder.py       # Prompt 組建器
│   └── 📁 utils/                    # 工具函數
│       └── yaml_loader.py          # YAML 載入器
├── 📁 data/
│   └── intent_tree.yaml            # 意圖樹定義檔
├── 📁 notebooks/
│   └── practice.ipynb              # 練習用 Notebook
└── 📁 tests/                        # 測試檔案
"""

# ====================================================================
# 📦 模組 1: src/models/intent_node.py - 意圖節點資料模型
# ====================================================================

INTENT_NODE_DOCS = """
🏷️ 模組：src/models/intent_node.py
用途：定義意圖樹的節點結構和相關操作

┌─────────────────────────────────────────────────────────────────────┐
│ 類別 (Classes)                                                      │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│ 🔹 NodeType (Enum)                                                  │
│    節點類型枚舉                                                      │
│    - TOPIC = "topic"     # 主題節點（父節點）                        │
│    - INTENT = "intent"   # 意圖節點（葉節點）                        │
│                                                                     │
│ 🔹 QueryType (Enum)                                                 │
│    查詢類型枚舉                                                      │
│    - POLICY = "Policy"       # 詢問規定、規則                        │
│    - PROCEDURE = "Procedure" # 詢問流程、步驟                        │
│    - INFO = "Info"           # 一般性詢問                            │
│                                                                     │
│ 🔹 IntentNode (Pydantic BaseModel)                                  │
│    意圖節點模型                                                      │
│    屬性：                                                            │
│    - id: str              →  唯一識別碼 (如 "leave_annual")          │
│    - name: str            →  顯示名稱 (如 "特休假")                  │
│    - type: NodeType       →  節點類型 (topic/intent)                 │
│    - query_type: QueryType → 查詢類型 (Policy/Procedure/Info)        │
│    - doc_source: str      →  文件來源 (規章辦法/SOP/FAQ)             │
│    - prompt: str          →  節點專屬提示詞                          │
│    - keywords: list[str]  →  關鍵詞列表                              │
│    - sample_questions: list[str] → 範例問句                         │
│    - children: list[IntentNode]  → 子節點列表（樹狀結構）            │
│                                                                     │
│ 🔹 IntentTree (Pydantic BaseModel)                                  │
│    意圖樹模型（整棵樹的根）                                          │
│    屬性：                                                            │
│    - version: str         →  版本號                                  │
│    - updated_at: str      →  更新時間                                │
│    - global_prompt: str   →  全域提示詞                              │
│    - nodes: list[IntentNode] → 根節點列表                            │
│                                                                     │
│    方法：                                                            │
│    ├── flatten_intents() -> dict[str, IntentNode]                   │
│    │   攤平樹狀結構，回傳 {intent_id: IntentNode} 字典               │
│    │   只保留 type=intent 的節點                                     │
│    │                                                                │
│    ├── get_node_by_id(node_id) -> IntentNode                        │
│    │   根據 ID 取得任意節點                                          │
│    │                                                                │
│    └── get_intent_path(intent_id) -> str                            │
│        取得意圖的完整路徑，如 "請假管理 > 特休假"                     │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
"""

# ====================================================================
# 📦 模組 2: src/models/classification.py - 分類結果模型
# ====================================================================

CLASSIFICATION_DOCS = """
🏷️ 模組：src/models/classification.py
用途：定義 LLM 分類輸出的結構化格式

┌─────────────────────────────────────────────────────────────────────┐
│ 類別 (Classes)                                                      │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│ 🔹 IntentClassification (Pydantic BaseModel)                        │
│    分類結果模型 - LLM 回傳的結構化資料                               │
│                                                                     │
│    屬性：                                                            │
│    ┌───────────────────────┬───────────────────────────────────────┐│
│    │ 欄位                  │ 說明                                  ││
│    ├───────────────────────┼───────────────────────────────────────┤│
│    │ intent_id: str        │ 匹配的意圖 ID (如 "leave_annual")     ││
│    │ intent_name: str      │ 意圖名稱 (如 "特休假")                ││
│    │ query_type: QueryType │ 查詢類型 (Policy/Procedure/Info)      ││
│    │ confidence: float     │ 信心分數 (0.0 ~ 1.0)                  ││
│    │ reasoning: str        │ 分類理由（簡短說明）                  ││
│    │ secondary_intents: list│ 次要相關意圖 ID 列表                 ││
│    │ clarification_needed  │ 需澄清時，說明需要什麼資訊            ││
│    └───────────────────────┴───────────────────────────────────────┘│
│                                                                     │
│    方法：                                                            │
│    ├── is_valid_intent() -> bool                                    │
│    │   判斷是否為有效意圖（非 chitchat/out_of_scope/unclear/unknown）│
│    │                                                                │
│    └── needs_clarification() -> bool                                │
│        判斷是否需要澄清                                              │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
"""

# ====================================================================
# 📦 模組 3: src/utils/yaml_loader.py - YAML 載入工具
# ====================================================================

YAML_LOADER_DOCS = """
🏷️ 模組：src/utils/yaml_loader.py
用途：載入並驗證意圖樹 YAML 檔案

┌─────────────────────────────────────────────────────────────────────┐
│ 函數 (Functions)                                                    │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│ 🔹 load_intent_tree(file_path: str | Path) -> IntentTree            │
│    載入意圖樹 YAML 檔案並轉換為 Pydantic 模型                        │
│                                                                     │
│    參數：                                                            │
│    - file_path: YAML 檔案路徑                                        │
│                                                                     │
│    回傳：                                                            │
│    - IntentTree: 意圖樹模型實例                                      │
│                                                                     │
│    例外：                                                            │
│    - FileNotFoundError: 檔案不存在                                   │
│    - yaml.YAMLError: YAML 格式錯誤                                   │
│    - ValidationError: Pydantic 資料驗證失敗                          │
│                                                                     │
│    使用範例：                                                        │
│    >>> from src.utils.yaml_loader import load_intent_tree           │
│    >>> tree = load_intent_tree("../data/intent_tree.yaml")          │
│    >>> print(tree.version)  # "1.0"                                 │
│                                                                     │
│ ──────────────────────────────────────────────────────────────────  │
│                                                                     │
│ 🔹 intent_tree_to_yaml_string(tree, include_prompts=False) -> str   │
│    將意圖樹轉換為簡潔的 YAML 字串（供 LLM Prompt 使用）              │
│                                                                     │
│    參數：                                                            │
│    - tree: IntentTree 模型                                           │
│    - include_prompts: 是否包含 prompt 欄位（預設 False）             │
│                                                                     │
│    回傳：                                                            │
│    - str: YAML 格式字串                                              │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
"""

# ====================================================================
# 📦 模組 4: src/classifier/prompt_builder.py - Prompt 組建器
# ====================================================================

PROMPT_BUILDER_DOCS = """
🏷️ 模組：src/classifier/prompt_builder.py
用途：組建意圖分類的 System Prompt

┌─────────────────────────────────────────────────────────────────────┐
│ 類別 (Classes)                                                      │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│ 🔹 PromptBuilder                                                    │
│    Prompt 組建器 - 負責生成 LLM 的 System Prompt                     │
│                                                                     │
│    初始化：                                                          │
│    >>> builder = PromptBuilder(intent_tree)                         │
│                                                                     │
│    方法：                                                            │
│    ┌─────────────────────────────────────────────────────────────┐  │
│    │ build_system_prompt() -> str                                │  │
│    │ 組建完整的 System Prompt，包含：                            │  │
│    │ - 角色定義（HR 知識庫意圖分類器）                           │  │
│    │ - 意圖樹結構（YAML 格式）                                   │  │
│    │ - 分類規則（優先順序、判斷依據）                            │  │
│    │ - 特殊情況處理（閒聊、超出範圍、不明確）                    │  │
│    │ - 分類範例（Few-shot learning）                             │  │
│    └─────────────────────────────────────────────────────────────┘  │
│                                                                     │
│    ┌─────────────────────────────────────────────────────────────┐  │
│    │ get_intent_prompt(intent_id) -> str                         │  │
│    │ 取得特定意圖的完整 Prompt（包含階層繼承）                   │  │
│    │ 用於後續 RAG 生成階段                                       │  │
│    │                                                             │  │
│    │ 組合順序：                                                  │  │
│    │ 1. global_prompt（全域提示詞）                              │  │
│    │ 2. 父節點 prompt（如 "請假管理" 的 prompt）                 │  │
│    │ 3. 當前節點 prompt（如 "特休假" 的 prompt）                 │  │
│    └─────────────────────────────────────────────────────────────┘  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
"""

# ====================================================================
# 📦 模組 5: src/classifier/intent_classifier.py - 主要分類器
# ====================================================================

INTENT_CLASSIFIER_DOCS = """
🏷️ 模組：src/classifier/intent_classifier.py
用途：使用 LLM 進行意圖分類（核心模組）

┌─────────────────────────────────────────────────────────────────────┐
│ 類別 (Classes)                                                      │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│ 🔹 IntentClassifier                                                 │
│    意圖分類器 - 專案的核心類別                                       │
│                                                                     │
│    初始化：                                                          │
│    >>> classifier = IntentClassifier(                               │
│    ...     intent_tree="../data/intent_tree.yaml",  # 可傳路徑或物件│
│    ...     model="gpt-4o-mini",                     # OpenAI 模型   │
│    ...     temperature=0.1,                         # 生成溫度      │
│    ...     api_key=None                             # 可選，從 env  │
│    ... )                                                            │
│                                                                     │
│    核心方法：                                                        │
│    ┌─────────────────────────────────────────────────────────────┐  │
│    │ 1️⃣ classify(query: str) -> IntentClassification             │  │
│    │    分類單一問題                                              │  │
│    │                                                             │  │
│    │    >>> result = classifier.classify("特休還有幾天？")        │  │
│    │    >>> print(result.intent_id)    # "leave_annual"          │  │
│    │    >>> print(result.confidence)   # 0.95                    │  │
│    │    >>> print(result.query_type)   # "Policy"                │  │
│    └─────────────────────────────────────────────────────────────┘  │
│                                                                     │
│    ┌─────────────────────────────────────────────────────────────┐  │
│    │ 2️⃣ classify_batch(queries: list[str]) -> list[...]          │  │
│    │    批次分類多個問題                                          │  │
│    │                                                             │  │
│    │    >>> results = classifier.classify_batch([                │  │
│    │    ...     "特休還有幾天？",                                 │  │
│    │    ...     "怎麼請假？",                                     │  │
│    │    ...     "年終什麼時候發？"                                │  │
│    │    ... ])                                                   │  │
│    └─────────────────────────────────────────────────────────────┘  │
│                                                                     │
│    ┌─────────────────────────────────────────────────────────────┐  │
│    │ 3️⃣ classify_with_context(query, conversation_history)       │  │
│    │    帶有對話歷史的分類（多輪對話場景）                        │  │
│    │                                                             │  │
│    │    >>> history = [                                          │  │
│    │    ...     {"role": "user", "content": "請假流程是什麼？"}, │  │
│    │    ...     {"role": "assistant", "content": "請假流程..."}  │  │
│    │    ... ]                                                    │  │
│    │    >>> result = classifier.classify_with_context(           │  │
│    │    ...     "那特休呢？",                                     │  │
│    │    ...     conversation_history=history                     │  │
│    │    ... )                                                    │  │
│    └─────────────────────────────────────────────────────────────┘  │
│                                                                     │
│    ┌─────────────────────────────────────────────────────────────┐  │
│    │ 4️⃣ get_intent_details(intent_id: str) -> dict               │  │
│    │    取得意圖的詳細資訊（用於後續 RAG）                        │  │
│    │                                                             │  │
│    │    >>> details = classifier.get_intent_details("leave_annual")│
│    │    >>> print(details["path"])       # "請假管理 > 特休假"   │  │
│    │    >>> print(details["doc_source"]) # "規章辦法"            │  │
│    │    >>> print(details["prompt"])     # 完整 prompt           │  │
│    └─────────────────────────────────────────────────────────────┘  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
"""

# ====================================================================
# 🔄 完整流程圖
# ====================================================================

PIPELINE_FLOW = """
🔄 意圖分類完整流程

┌─────────────────────────────────────────────────────────────────────┐
│                                                                     │
│  📥 輸入                                                            │
│  ┌───────────────────────────────────────┐                          │
│  │ 用戶問題: "我的特休還有幾天？"        │                          │
│  └───────────────────────────────────────┘                          │
│                      │                                              │
│                      ▼                                              │
│  ┌───────────────────────────────────────┐                          │
│  │ 1. yaml_loader.load_intent_tree()    │  ← 載入意圖樹 YAML        │
│  │    ↓                                  │                          │
│  │ 2. PromptBuilder.build_system_prompt()│ ← 組建 System Prompt    │
│  │    ↓                                  │                          │
│  │ 3. IntentClassifier.classify()       │  ← 呼叫 OpenAI API       │
│  │    ↓                                  │                          │
│  │ 4. instructor 解析 JSON → Pydantic   │  ← 結構化輸出             │
│  └───────────────────────────────────────┘                          │
│                      │                                              │
│                      ▼                                              │
│  📤 輸出                                                            │
│  ┌───────────────────────────────────────┐                          │
│  │ IntentClassification(                 │                          │
│  │   intent_id = "leave_annual",         │                          │
│  │   intent_name = "特休假",             │                          │
│  │   query_type = "Policy",              │                          │
│  │   confidence = 0.95,                  │                          │
│  │   reasoning = "詢問特休天數規定",     │                          │
│  │   secondary_intents = [],             │                          │
│  │   clarification_needed = None         │                          │
│  │ )                                     │                          │
│  └───────────────────────────────────────┘                          │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
"""

# ====================================================================
# 🌳 意圖樹結構
# ====================================================================

INTENT_TREE_STRUCTURE = """
🌳 意圖樹結構 (data/intent_tree.yaml)

┌─────────────────────────────────────────────────────────────────────┐
│                                                                     │
│   intent_tree.yaml                                                  │
│   ├── version: "1.0"                                                │
│   ├── updated_at: "2025-12-19"                                      │
│   ├── global_prompt: "你是 HR 智能助手..."                          │
│   └── nodes:                                                        │
│                                                                     │
│       📁 leave (請假管理) [topic]                                   │
│       ├── 🏷️ leave_annual (特休假) [intent, Policy]                 │
│       ├── 🏷️ leave_sick (病假) [intent, Policy]                     │
│       ├── 🏷️ leave_personal (事假) [intent, Policy]                 │
│       └── 🏷️ leave_process (請假流程) [intent, Procedure]           │
│                                                                     │
│       📁 salary (薪酬福利) [topic]                                  │
│       ├── 🏷️ salary_bonus (年終獎金) [intent, Policy]               │
│       ├── 🏷️ salary_payslip (薪資單查詢) [intent, Procedure]        │
│       └── 🏷️ salary_insurance (勞健保) [intent, Info]               │
│                                                                     │
│       📁 attendance (考勤管理) [topic]                              │
│       ├── 🏷️ attendance_clock (打卡規定) [intent, Policy]           │
│       └── 🏷️ attendance_overtime (加班規定) [intent, Policy]        │
│                                                                     │
│       📁 _system (系統保留) [topic]                                 │
│       ├── 🏷️ chitchat (閒聊)                                        │
│       ├── 🏷️ out_of_scope (超出範圍)                                │
│       ├── 🏷️ unclear (問題不明確)                                   │
│       └── 🏷️ unknown (無法識別)                                     │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘

圖例：
  📁 topic  = 主題節點（分類用，不可直接匹配）
  🏷️ intent = 意圖節點（可匹配的葉節點）
  [Policy]    = 查詢規定/規則
  [Procedure] = 查詢流程/步驟
  [Info]      = 一般性詢問
"""

# ====================================================================
# 📚 提供給 Notebook 使用的函數
# ====================================================================

def show_project_structure():
    """顯示專案結構"""
    print(PROJECT_STRUCTURE)

def show_module_docs(module_name: str = None):
    """
    顯示模組說明
    
    Args:
        module_name: 模組名稱，可選值：
            - "intent_node": 意圖節點模型
            - "classification": 分類結果模型
            - "yaml_loader": YAML 載入器
            - "prompt_builder": Prompt 組建器
            - "intent_classifier": 意圖分類器
            - None: 顯示所有模組
    """
    docs = {
        "intent_node": INTENT_NODE_DOCS,
        "classification": CLASSIFICATION_DOCS,
        "yaml_loader": YAML_LOADER_DOCS,
        "prompt_builder": PROMPT_BUILDER_DOCS,
        "intent_classifier": INTENT_CLASSIFIER_DOCS,
    }
    
    if module_name is None:
        for name, doc in docs.items():
            print(doc)
            print("\n" + "="*70 + "\n")
    elif module_name in docs:
        print(docs[module_name])
    else:
        print(f"❌ 未知模組：{module_name}")
        print(f"可用模組：{list(docs.keys())}")

def show_pipeline():
    """顯示完整流程圖"""
    print(PIPELINE_FLOW)

def show_intent_tree():
    """顯示意圖樹結構"""
    print(INTENT_TREE_STRUCTURE)

def show_all():
    """顯示所有說明"""
    print("\n" + "="*70)
    print("📁 專案結構")
    print("="*70)
    show_project_structure()
    
    print("\n" + "="*70)
    print("📦 模組說明")
    print("="*70)
    show_module_docs()
    
    print("\n" + "="*70)
    print("🔄 完整流程")
    print("="*70)
    show_pipeline()
    
    print("\n" + "="*70)
    print("🌳 意圖樹結構")
    print("="*70)
    show_intent_tree()


# ====================================================================
# 使用說明
# ====================================================================

if __name__ == "__main__":
    print("""
    📚 HR 意圖分類器 - 專案程式說明
    
    在 Jupyter Notebook 中使用：
    
    >>> from project_guide import *
    
    >>> show_project_structure()    # 顯示專案結構
    >>> show_module_docs()          # 顯示所有模組說明
    >>> show_module_docs("intent_classifier")  # 顯示特定模組
    >>> show_pipeline()             # 顯示完整流程圖
    >>> show_intent_tree()          # 顯示意圖樹結構
    >>> show_all()                  # 顯示所有說明
    """)
