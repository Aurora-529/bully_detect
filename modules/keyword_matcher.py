import json
import re
from typing import Dict, List, Tuple

class KeywordMatcher:
    def __init__(self, keywords_path: str = "./data/keywords.json"):
        self.keywords = self.load_keywords(keywords_path)
        self.categories = list(self.keywords.keys())
        
    def load_keywords(self, keywords_path: str) -> Dict[str, List[str]]:
        with open(keywords_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def match_keywords(self, text: str) -> Dict[str, List[str]]:
        matched_keywords = {category: [] for category in self.categories}
        
        for category, words in self.keywords.items():
            for word in words:
                # 中文匹配不需要单词边界，直接查找子字符串
                if word in text:
                    matched_keywords[category].append(word)
        
        # 移除空列表
        matched_keywords = {k: v for k, v in matched_keywords.items() if v}
        return matched_keywords
    
    def count_matches(self, text: str) -> Dict[str, int]:
        matched = self.match_keywords(text)
        return {category: len(words) for category, words in matched.items()}
    
    def get_match_score(self, text: str) -> float:
        """计算关键词匹配得分，范围0-1"""
        import math
        
        matched_keywords = self.match_keywords(text)
        if not matched_keywords:
            return 0.0
        
        # 计算匹配的关键词数量
        matched_count = sum(len(words) for words in matched_keywords.values())
        
        # 提高得分计算的敏感度，使用平方根函数增强小数量匹配的得分
        # 平方根函数使得少量关键词匹配也能得到较高的分数
        score = math.sqrt(matched_count) / math.sqrt(10)  # 最多考虑10个关键词
        score = min(1.0, score)  # 确保分数在0-1之间
        
        return score
