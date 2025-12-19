"""
意圖分類器測試

注意：大部分測試需要 OpenAI API Key，
若無 API Key 可執行 test_yaml_loader.py 進行基本測試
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
