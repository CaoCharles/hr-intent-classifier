"""
YAML 載入測試
"""

import pytest
from pathlib import Path
from src.utils.yaml_loader import load_intent_tree, intent_tree_to_yaml_string
from src.models.intent_node import IntentTree, NodeType


# 測試資料路徑
TEST_YAML_PATH = Path(__file__).parent / "fixtures" / "test_intent_tree.yaml"


class TestLoadIntentTree:
    """意圖樹載入測試"""
    
    def test_load_valid_yaml(self):
        """測試載入有效的 YAML 檔案"""
        tree = load_intent_tree(TEST_YAML_PATH)
        
        assert isinstance(tree, IntentTree)
        assert tree.version == "1.0"
        assert tree.updated_at == "2025-12-19T10:00:00Z"
        assert tree.global_prompt is not None
    
    def test_load_with_string_path(self):
        """測試使用字串路徑載入"""
        tree = load_intent_tree(str(TEST_YAML_PATH))
        assert isinstance(tree, IntentTree)
    
    def test_load_nonexistent_file(self):
        """測試載入不存在的檔案"""
        with pytest.raises(FileNotFoundError):
            load_intent_tree("nonexistent.yaml")
    
    def test_nodes_structure(self):
        """測試節點結構"""
        tree = load_intent_tree(TEST_YAML_PATH)
        
        # 檢查根節點
        assert len(tree.nodes) > 0
        
        # 檢查第一個節點（請假管理）
        leave_node = tree.nodes[0]
        assert leave_node.id == "leave"
        assert leave_node.name == "請假管理"
        assert leave_node.type == "topic"
        assert len(leave_node.children) > 0
    
    def test_intent_node_fields(self):
        """測試意圖節點欄位"""
        tree = load_intent_tree(TEST_YAML_PATH)
        
        # 找到特休假意圖
        leave_annual = None
        for node in tree.nodes:
            for child in node.children:
                if child.id == "leave_annual":
                    leave_annual = child
                    break
        
        assert leave_annual is not None
        assert leave_annual.type == "intent"
        assert leave_annual.query_type == "Policy"
        assert leave_annual.doc_source == "規章辦法"
        assert "特休" in leave_annual.keywords
        assert len(leave_annual.sample_questions) > 0


class TestIntentTreeMethods:
    """意圖樹方法測試"""
    
    @pytest.fixture
    def tree(self):
        return load_intent_tree(TEST_YAML_PATH)
    
    def test_flatten_intents(self, tree):
        """測試攤平意圖"""
        intents = tree.flatten_intents()
        
        # 應只包含 intent 類型的節點
        assert "leave_annual" in intents
        assert "leave_sick" in intents
        assert "leave_process" in intents
        assert "salary_bonus" in intents
        
        # 不應包含 topic 類型的節點
        assert "leave" not in intents
        assert "salary" not in intents
    
    def test_get_node_by_id(self, tree):
        """測試根據 ID 取得節點"""
        node = tree.get_node_by_id("leave_annual")
        
        assert node is not None
        assert node.id == "leave_annual"
        assert node.name == "特休假"
    
    def test_get_node_by_id_not_found(self, tree):
        """測試取得不存在的節點"""
        node = tree.get_node_by_id("nonexistent")
        assert node is None
    
    def test_get_intent_path(self, tree):
        """測試取得意圖路徑"""
        path = tree.get_intent_path("leave_annual")
        assert path == "請假管理 > 特休假"
        
        path = tree.get_intent_path("salary_bonus")
        assert path == "薪酬福利 > 年終獎金"
    
    def test_get_intent_path_not_found(self, tree):
        """測試不存在的意圖路徑"""
        path = tree.get_intent_path("nonexistent")
        assert path == "nonexistent"


class TestIntentTreeToYamlString:
    """YAML 字串轉換測試"""
    
    @pytest.fixture
    def tree(self):
        return load_intent_tree(TEST_YAML_PATH)
    
    def test_to_yaml_string(self, tree):
        """測試轉換為 YAML 字串"""
        yaml_str = intent_tree_to_yaml_string(tree)
        
        assert isinstance(yaml_str, str)
        assert len(yaml_str) > 0
        assert "leave_annual" in yaml_str
        assert "特休假" in yaml_str
    
    def test_to_yaml_string_without_prompts(self, tree):
        """測試不包含 prompts 的 YAML 字串"""
        yaml_str = intent_tree_to_yaml_string(tree, include_prompts=False)
        
        # 應該包含基本資訊
        assert "id:" in yaml_str
        assert "name:" in yaml_str
        
    def test_to_yaml_string_with_prompts(self, tree):
        """測試包含 prompts 的 YAML 字串"""
        yaml_str = intent_tree_to_yaml_string(tree, include_prompts=True)
        
        # 應該包含 prompt
        assert "prompt:" in yaml_str
