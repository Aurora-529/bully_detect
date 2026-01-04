import nltk
import os
from nltk.tokenize import sent_tokenize
from nltk.corpus import stopwords
from typing import Dict, List, Tuple
import re 
import jieba
import urllib.error

# 设置NLTK数据路径为项目内的nltk_data文件夹
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
nltk_data_path = os.path.join(project_root, 'nltk_data')

# 确保nltk_data文件夹存在
if not os.path.exists(nltk_data_path):
    os.makedirs(nltk_data_path)

# 将项目内的nltk_data文件夹添加到NLTK数据路径的最前面
if nltk_data_path not in nltk.data.path:
    nltk.data.path.insert(0, nltk_data_path)

# 下载必要的NLTK资源
def download_nltk_resources():
    # 网络资源下载失败时的处理
    def try_download(resource_name):
        try:
            nltk.data.find(resource_name)
            return True
        except LookupError:
            try:
                # 保存原始URL
                original_url = nltk.downloader.DOWNLOAD_URL
                
                # 设置国内镜像URL（中国科学技术大学）
                nltk.downloader.DOWNLOAD_URL = 'http://mirrors.ustc.edu.cn/nltk_data/'
                
                # 下载资源
                nltk.download(resource_name.split('/')[-1], download_dir=nltk_data_path)
                
                # 恢复原始URL
                nltk.downloader.DOWNLOAD_URL = original_url
                
                return True
            except urllib.error.URLError:
                print(f"警告: 无法下载NLTK资源 {resource_name} (网络连接问题)")
                print(f"建议: 手动下载资源到 {nltk_data_path} 目录")
                return False
            except Exception as e:
                print(f"警告: 下载NLTK资源 {resource_name} 时出错: {e}")
                return False
    
    # 尝试下载必要的资源
    try_download('tokenizers/punkt')
    # try_download('tokenizers/punkt_tab')  # 暂时注释，避免下载有问题的资源
    try_download('corpora/stopwords')

class ContextAnalyzer:
    def __init__(self):
        download_nltk_resources()
        # 安全加载英文停用词
        try:
            self.stop_words = set(stopwords.words('english'))
        except LookupError:
            # 如果无法加载NLTK停用词，使用空集合
            self.stop_words = set()
        self.chinese_stop_words = self.load_chinese_stop_words()
        
        # 语境识别的关键词规则（减少正则依赖）
        self.context_keywords = {
            "sarcasm": {
                "positive_indicators": ["哈哈", "笑死", "太有趣了", "不错", "厉害", "真棒", "我觉得", "我认为", "看起来", "好像"],
                "negative_indicators": ["笨", "傻", "蠢", "没用", "垃圾", "废物", "菜鸡", "弱智", "白痴", "脑残", "丑", "胖", "矮", "矬"]
            },
            "exclusion": {
                "indicators": ["别和", "不要理", "孤立", "排挤", "排斥", "不欢迎", "滚出去", "离开", "别来", "别靠近", "别参加", "别加入", "别跟", "不要和", "躲开"]
            },
            "malicious_joke": {
                "joke_indicators": ["开个玩笑", "只是玩笑", "开玩笑而已", "逗你玩", "闹着玩", "玩笑而已"],
                "negative_indicators": ["笨", "傻", "蠢", "没用", "垃圾", "废物", "菜鸡", "弱智", "白痴", "脑残", "丑", "胖", "矮", "矬"]
            },
            "comparison": {
                "comparison_indicators": ["比", "不如", "比不上", "最差", "最丑", "最胖", "最弱", "最小", "最少", "最多"],
                "negative_indicators": ["笨", "傻", "蠢", "没用", "垃圾", "废物", "菜鸡", "弱智", "白痴", "脑残", "丑", "胖", "矮", "矬"]
            }
        }
    
    def load_chinese_stop_words(self) -> set:
        """加载中文停用词"""
        return {
            '的', '了', '和', '是', '就', '在', '有', '我', '这', '那',
            '你', '他', '她', '它', '们', '也', '都', '不', '要', '还',
            '很', '非常', '太', '真', '好', '吗', '呢', '啊', '吧', '啦'
        }
    
    def analyze_sentiment(self, text: str) -> Dict[str, float]:
        """分析文本情感（纯自定义中文情感模型）"""
        # 中文情感词字典，带权重
        negative_words = {
            "傻": 1.0, "笨": 1.0, "蠢": 1.0, "呆": 0.8, "痴": 0.8, "憨": 0.8, 
            "弱智": 1.5, "白痴": 1.5, "脑残": 1.5, "智障": 1.5,
            "丑": 1.0, "胖": 0.9, "矮": 0.9, "矬": 1.0, "穷": 0.9, 
            "脏": 1.0, "臭": 1.0, "恶心": 1.2, "讨厌": 1.0, "烦人": 0.9,
            "垃圾": 1.5, "废物": 1.5, "没用": 1.0, "loser": 1.5, "窝囊废": 1.5, 
            "王八蛋": 1.5, "畜生": 1.5, "禽兽": 1.5,
            "不要脸": 1.2, "没教养": 1.2, "没素质": 1.2, "野种": 2.0, "杂种": 2.0, 
            "贱货": 1.8, "婊子": 1.8, "嫖客": 1.5
        }
        
        positive_words = {
            "好": 1.0, "棒": 1.2, "优秀": 1.5, "聪明": 1.2, "漂亮": 1.2, 
            "帅": 1.2, "可爱": 1.0, "善良": 1.5, "友好": 1.2, "开心": 1.0,
            "棒极了": 1.5, "太好了": 1.2, "优秀": 1.5, "太棒了": 1.5, "真好": 1.0
        }
        
        # 分词并移除停用词
        tokens = self.tokenize_text(text)
        tokens = self.remove_stop_words(tokens)
        
        # 计算情感分数
        neg_score = 0.0
        pos_score = 0.0
        
        for token in tokens:
            if token in negative_words:
                neg_score += negative_words[token]
            if token in positive_words:
                pos_score += positive_words[token]
        
        # 归一化处理
        total_score = neg_score + pos_score + 1.0  # 加1避免除以0
        
        sentiment = {
            "neg": round(neg_score / total_score, 3),
            "pos": round(pos_score / total_score, 3),
            "neu": round(1.0 - (neg_score + pos_score) / total_score, 3),
            "compound": round((pos_score - neg_score) / total_score, 3)
        }
        
        return sentiment
    
    def match_context_patterns(self, text: str) -> Dict[str, List[str]]:
        """匹配语境模式（基于关键词规则）"""
        matched_patterns = {}
        tokens = self.tokenize_text(text)
        tokens_str = " ".join(tokens)
        
        # 检测讽刺（积极指示词 + 消极指示词）
        sarcasm_rules = []
        if any(indicator in text for indicator in self.context_keywords["sarcasm"]["positive_indicators"]):
            if any(indicator in text for indicator in self.context_keywords["sarcasm"]["negative_indicators"]):
                sarcasm_rules.append("讽刺：积极表达后接消极内容")
        if sarcasm_rules:
            matched_patterns["sarcasm"] = sarcasm_rules
        
        # 检测排挤（存在排挤指示词）
        exclusion_rules = []
        for indicator in self.context_keywords["exclusion"]["indicators"]:
            if indicator in text:
                exclusion_rules.append(f"排挤：包含 '{indicator}'")
        if exclusion_rules:
            matched_patterns["exclusion"] = exclusion_rules
        
        # 检测恶意玩笑（玩笑指示词 + 消极指示词）
        joke_rules = []
        if any(indicator in text for indicator in self.context_keywords["malicious_joke"]["joke_indicators"]):
            if any(indicator in text for indicator in self.context_keywords["malicious_joke"]["negative_indicators"]):
                joke_rules.append("恶意玩笑：玩笑表达后接消极内容")
        if joke_rules:
            matched_patterns["malicious_joke"] = joke_rules
        
        # 检测比较（比较指示词 + 消极指示词）
        comparison_rules = []
        if any(indicator in text for indicator in self.context_keywords["comparison"]["comparison_indicators"]):
            if any(indicator in text for indicator in self.context_keywords["comparison"]["negative_indicators"]):
                comparison_rules.append("比较：比较表达后接消极内容")
        if comparison_rules:
            matched_patterns["comparison"] = comparison_rules
        
        return matched_patterns
    
    def tokenize_text(self, text: str) -> List[str]:
        """分词处理"""
        # 使用jieba进行中文分词，返回列表形式
        return list(jieba.cut(text))
    
    def remove_stop_words(self, tokens: List[str]) -> List[str]:
        """移除停用词"""
        return [token for token in tokens if token.lower() not in self.stop_words and token not in self.chinese_stop_words]
    
    def analyze_sentence(self, sentence: str) -> Dict[str, any]:
        """分析单个句子的情感和语境"""
        sentiment = self.analyze_sentiment(sentence)
        matched_patterns = self.match_context_patterns(sentence)
        
        # 计算句子级的语境得分
        sentence_score = max(0.0, abs(sentiment['neg']))
        pattern_weight = 0.2
        sentence_score += min(0.8, len(matched_patterns) * pattern_weight)
        sentence_score = min(1.0, sentence_score)
        
        return {
            "sentence": sentence,
            "sentiment": sentiment,
            "matched_patterns": matched_patterns,
            "context_score": sentence_score,
            "context_types": list(matched_patterns.keys())
        }
    
    def get_context_score(self, text: str) -> float:
        """计算语境分析得分，范围0-1"""
        # 使用句子级分析（使用自定义中文句子分割）
        sentences = self.split_sentences_chinese(text)
        if not sentences:
            return 0.0
        
        # 对每个句子进行分析并计算平均得分
        total_score = 0.0
        for sentence in sentences:
            sentence_result = self.analyze_sentence(sentence)
            total_score += sentence_result["context_score"]
        
        return min(1.0, total_score / len(sentences))
    
    def split_sentences_chinese(self, text: str) -> List[str]:
        """中文句子分割（简单实现）"""
        if not text:
            return []
        
        # 中文句子结束符
        sentence_endings = {'。', '！', '？', ';', '；', '\n'}
        sentences = []
        current_sentence = ""
        
        for char in text:
            current_sentence += char
            if char in sentence_endings:
                if current_sentence.strip():
                    sentences.append(current_sentence.strip())
                    current_sentence = ""
        
        # 添加最后一个句子（如果有的话）
        if current_sentence.strip():
            sentences.append(current_sentence.strip())
        
        return sentences
    
    def analyze_context(self, text: str) -> Dict[str, any]:
        """综合语境分析"""
        # 句子级分析（使用自定义中文句子分割，不依赖NLTK）
        sentences = self.split_sentences_chinese(text)
        sentence_results = []
        all_matched_patterns = {}
        
        for sentence in sentences:
            sentence_result = self.analyze_sentence(sentence)
            sentence_results.append(sentence_result)
            
            # 合并所有匹配的模式
            for context_type, patterns in sentence_result["matched_patterns"].items():
                if context_type not in all_matched_patterns:
                    all_matched_patterns[context_type] = []
                all_matched_patterns[context_type].extend(patterns)
        
        # 去重合并的模式
        for context_type in all_matched_patterns:
            all_matched_patterns[context_type] = list(set(all_matched_patterns[context_type]))
        
        # 计算整体得分
        context_score = self.get_context_score(text)
        
        # 计算整体情感（基于所有句子的平均）
        if sentences:
            total_neg = sum(r["sentiment"]["neg"] for r in sentence_results)
            total_pos = sum(r["sentiment"]["pos"] for r in sentence_results)
            total_neu = sum(r["sentiment"]["neu"] for r in sentence_results)
            total_compound = sum(r["sentiment"]["compound"] for r in sentence_results)
            
            overall_sentiment = {
                "neg": round(total_neg / len(sentences), 3),
                "pos": round(total_pos / len(sentences), 3),
                "neu": round(total_neu / len(sentences), 3),
                "compound": round(total_compound / len(sentences), 3)
            }
        else:
            overall_sentiment = {"neg": 0.0, "pos": 0.0, "neu": 1.0, "compound": 0.0}
        
        return {
            "overall_sentiment": overall_sentiment,
            "overall_matched_patterns": all_matched_patterns,
            "context_score": context_score,
            "context_types": list(all_matched_patterns.keys()),
            "sentence_analysis": sentence_results,
            "total_sentences": len(sentences)
        }
