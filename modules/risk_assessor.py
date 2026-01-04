from typing import Dict, Tuple, Any
from config import RISK_LEVELS, RISK_THRESHOLDS, VIDEO_RECOGNITION_CONFIG

class RiskAssessor:
    def __init__(self):
        self.risk_levels = RISK_LEVELS
        self.risk_thresholds = RISK_THRESHOLDS
        # 加载视频分析相关配置
        self.analysis_weights = VIDEO_RECOGNITION_CONFIG['analysis_weights']
    
    def calculate_risk_score(self, keyword_score: float, context_score: float, 
                           video_score: float = 0.0,
                           keyword_weight: float = None, context_weight: float = None, 
                           video_weight: float = None) -> float:
        """
        计算综合风险分数
        
        Args:
            keyword_score: 关键词匹配得分 (0-1)
            context_score: 语境分析得分 (0-1)
            video_score: 视频分析得分 (0-1)
            keyword_weight: 关键词得分权重
            context_weight: 语境得分权重
            video_weight: 视频分析得分权重
            
        Returns:
            综合风险分数 (0-1)
        """
        # 使用配置文件中的权重或默认值
        kw_weight = keyword_weight or self.analysis_weights['keyword_weight']
        ctx_weight = context_weight or self.analysis_weights['context_weight']
        vid_weight = video_weight or self.analysis_weights['video_weight']
        
        # 确保权重总和为1
        total_weight = kw_weight + ctx_weight + vid_weight
        if total_weight != 1.0:
            kw_weight /= total_weight
            ctx_weight /= total_weight
            vid_weight /= total_weight
        
        # 计算加权平均分
        risk_score = (keyword_score * kw_weight) + (context_score * ctx_weight) + (video_score * vid_weight)
        
        # 确保分数在0-1范围内
        return max(0.0, min(1.0, risk_score))
    
    def determine_risk_level(self, risk_score: float) -> str:
        """
        根据风险分数确定风险等级
        
        Args:
            risk_score: 综合风险分数 (0-1)
            
        Returns:
            风险等级 (low, medium, high, critical)
        """
        if risk_score >= self.risk_thresholds["critical"]:
            return "critical"
        elif risk_score >= self.risk_thresholds["high"]:
            return "high"
        elif risk_score >= self.risk_thresholds["medium"]:
            return "medium"
        elif risk_score >= self.risk_thresholds["low"]:
            return "low"
        else:
            return "low"
    
    def get_risk_description(self, risk_level: str) -> str:
        """
        获取风险等级的中文描述
        
        Args:
            risk_level: 风险等级 (low, medium, high, critical)
            
        Returns:
            风险等级的中文描述
        """
        return self.risk_levels.get(risk_level, "未知风险")
    
    def assess_risk(self, keyword_score: float, context_score: float, video_score: float = 0.0) -> Dict[str, Any]:
        """
        进行完整的风险评估
        
        Args:
            keyword_score: 关键词匹配得分
            context_score: 语境分析得分
            video_score: 视频分析得分
            
        Returns:
            风险评估结果字典
        """
        # 计算综合风险分数
        risk_score = self.calculate_risk_score(keyword_score, context_score, video_score)
        
        # 确定风险等级
        risk_level = self.determine_risk_level(risk_score)
        
        # 获取风险等级描述
        risk_description = self.get_risk_description(risk_level)
        
        # 生成评估报告
        assessment = {
            "keyword_score": keyword_score,
            "context_score": context_score,
            "video_score": video_score,
            "risk_score": risk_score,
            "risk_level": risk_level,
            "risk_description": risk_description,
            "risk_details": self._get_risk_details(risk_level)
        }
        
        return assessment
    
    def _get_risk_details(self, risk_level: str) -> Dict[str, str]:
        """
        获取不同风险等级的详细说明
        
        Args:
            risk_level: 风险等级
            
        Returns:
            风险等级详细说明
        """
        risk_details = {
            "low": {
                "description": "内容不包含不适当语言，未构成明显欺凌",
                "suggestion": "持续观察，无需立即干预"
            },
            "medium": {
                "description": "内容包含一定的攻击性语言或行为，可能构成欺凌",
                "suggestion": "需要关注并适当干预"
            },
            "high": {
                "description": "内容包含明显的欺凌行为，如侮辱、威胁或排挤",
                "suggestion": "立即干预，采取适当措施"
            },
            "critical": {
                "description": "内容包含严重的暴力威胁或极端侮辱，构成严重欺凌",
                "suggestion": "立即采取紧急措施，保护受害者安全"
            }
        }
        
        return risk_details.get(risk_level, {})
