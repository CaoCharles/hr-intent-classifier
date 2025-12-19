# HR 知識庫意圖偵測系統

基於 LLM 的意圖分類器，用於 HR 知識庫智能助手。系統讀取 YAML 格式的意圖決策樹，分析員工提問並回傳結構化的分類結果。

## 功能特色

- 📖 **YAML 意圖樹配置** - 靈活定義意圖層級結構
- 🎯 **精準意圖分類** - 使用 GPT-4o-mini 進行語意理解
- 📊 **結構化輸出** - 使用 Instructor + Pydantic 確保輸出格式
- 🔄 **多意圖支援** - 識別主要與次要意圖
- ❓ **澄清機制** - 自動判斷是否需要向用戶澄清

## 技術棧

- Python 3.11+
- OpenAI API (GPT-4o-mini)
- Pydantic v2
- Instructor
- PyYAML

## 安裝

### 使用 uv（推薦）

```bash
# 進入專案目錄
cd intent_classifier

# 安裝依賴
uv sync

# 安裝開發依賴
uv sync --extra dev
```

### 使用 pip

```bash
pip install -e .
pip install -e ".[dev]"  # 包含開發依賴
```

## 設定

1. 複製環境變數範例檔案：

```bash
cp .env.example .env
```

2. 編輯 `.env` 檔案，設定 OpenAI API Key：

```
OPENAI_API_KEY=your_api_key_here
```

## 快速開始

```python
from src.classifier.intent_classifier import IntentClassifier

# 初始化分類器
classifier = IntentClassifier("data/intent_tree.yaml")

# 分類問題
result = classifier.classify("我的特休還有幾天？")

print(f"意圖：{result.intent_name} ({result.intent_id})")
print(f"類型：{result.query_type}")
print(f"信心：{result.confidence:.2f}")
print(f"理由：{result.reasoning}")
```

## 執行範例

```bash
uv run python examples/basic_usage.py
```

## 測試

```bash
# 執行所有測試
uv run pytest tests/ -v

# 只執行 YAML 載入測試（不需 API Key）
uv run pytest tests/test_yaml_loader.py -v
```

## 專案結構

```
intent_classifier/
├── pyproject.toml              # 專案配置
├── config/
│   └── settings.py             # 環境變數管理
├── data/
│   └── intent_tree.yaml        # 意圖樹定義
├── prompts/
│   └── initial_prompt.md       # 初版提示詞參考
├── src/
│   ├── models/
│   │   ├── intent_node.py      # 意圖節點模型
│   │   └── classification.py   # 分類結果模型
│   ├── classifier/
│   │   ├── prompt_builder.py   # Prompt 組建器
│   │   └── intent_classifier.py # 主分類器
│   └── utils/
│       └── yaml_loader.py      # YAML 載入工具
├── tests/                      # 測試
└── examples/                   # 使用範例
```

## 意圖樹格式

意圖樹使用 YAML 格式定義，支援巢狀結構：

```yaml
version: "1.0"
updated_at: "2025-12-19T10:00:00Z"
global_prompt: |
  你是 HR 智能助手...

nodes:
  - id: leave
    name: 請假管理
    type: topic
    children:
      - id: leave_annual
        name: 特休假
        type: intent
        query_type: Policy
        keywords:
          - 特休
          - 年假
        sample_questions:
          - 我的特休還有幾天？
```

## License

MIT
