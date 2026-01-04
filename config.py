# 项目配置文件

# 风险等级配置
RISK_LEVELS = {
    "low": "低风险",
    "medium": "中风险",
    "high": "高风险",
    "critical": "极高风险"
}

# 风险等级阈值
RISK_THRESHOLDS = {
    "low": 0.1,
    "medium": 0.3,
    "high": 0.6,
    "critical": 0.8
}

# 语音识别配置
SPEECH_RECOGNITION_CONFIG = {
    "language": "zh-CN",
    "sample_rate": 16000,
    "chunk_size": 1024
}

# 模型配置
MODEL_CONFIG = {
    "model_path": "./models/bully_detect_model.h5",
    "tokenizer_path": "./models/tokenizer.pickle",
    "max_length": 100
}

# 视频识别配置
VIDEO_RECOGNITION_CONFIG = {
    "yolo_model_path": "yolov8n.pt",  # YOLO模型路径，默认使用预训练模型
    "frame_skip": 5,  # 每5帧分析一次，提高效率
    "confidence_threshold": 0.5,  # 检测置信度阈值
    "iou_threshold": 0.4,  # 重叠区域阈值
    "analysis_weights": {
        "keyword_weight": 0.3,  # 关键词权重
        "context_weight": 0.2,  # 语境权重
        "video_weight": 0.5  # 视频分析权重
    }
}

# 视频行为类别
VIDEO_BEHAVIOR_CATEGORIES = {
    "fighting": "肢体冲突",
    "pushing": "推搡",
    "pulling": "拉扯",
    "pointing": "指手画脚",
    "group_surrounding": "群体包围",
    "malicious_approaching": "恶意接近",
    "escaping": "躲避/逃跑",
    "kicking": "踢打",
    "falling": "跌倒",
    "threatening_gesture": "威胁手势",
    "snatching": "抢夺",
    "blocking": "围堵",
    "teasing": "嘲笑/侮辱",
    "isolating": "孤立",
    "combined_behavior": "行为组合"
}

# 视频行为风险权重
VIDEO_BEHAVIOR_RISK_WEIGHTS = {
    "fighting": 1.0,
    "pushing": 0.8,
    "pulling": 0.7,
    "pointing": 0.5,
    "group_surrounding": 0.6,
    "malicious_approaching": 0.7,
    "escaping": 0.8,
    "kicking": 0.9,
    "falling": 0.8,
    "threatening_gesture": 0.8,
    "snatching": 0.9,
    "blocking": 0.7,
    "teasing": 0.6,
    "isolating": 0.7,
    "combined_behavior": 1.0
}
