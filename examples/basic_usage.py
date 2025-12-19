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
