#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from modules.keyword_matcher import KeywordMatcher
from modules.context_analyzer import ContextAnalyzer
from modules.speech_to_text import SpeechToTextConverter
from modules.risk_assessor import RiskAssessor
from modules.video_analyzer import VideoAnalyzer

class BullyDetector:
    def __init__(self):
        self.keyword_matcher = KeywordMatcher()
        self.context_analyzer = ContextAnalyzer()
        self.speech_converter = SpeechToTextConverter()
        self.risk_assessor = RiskAssessor()
        self.video_analyzer = VideoAnalyzer()
    
    def analyze_text(self, text: str) -> dict:
        """分析文本内容"""
        # 关键词匹配
        keyword_matches = self.keyword_matcher.match_keywords(text)
        keyword_count = self.keyword_matcher.count_matches(text)
        keyword_score = self.keyword_matcher.get_match_score(text)
        
        # 语境分析
        context_analysis = self.context_analyzer.analyze_context(text)
        context_score = context_analysis['context_score']
        
        # 风险评估
        risk_assessment = self.risk_assessor.assess_risk(keyword_score, context_score)
        
        # 整合结果
        result = {
            "original_text": text,
            "keyword_analysis": {
                "matches": keyword_matches,
                "counts": keyword_count,
                "score": keyword_score
            },
            "context_analysis": context_analysis,
            "risk_assessment": risk_assessment
        }
        
        return result
    
    def analyze_audio(self, audio_file_path: str) -> dict:
        """分析音频内容"""
        # 语音转文本
        text = self.speech_converter.convert_audio_to_text(audio_file_path)
        
        if text:
            # 分析转换后的文本
            analysis_result = self.analyze_text(text)
            analysis_result["audio_file"] = audio_file_path
            return analysis_result
        else:
            return {
                "audio_file": audio_file_path,
                "error": "无法从音频中识别文本"
            }
    
    def analyze_video(self, video_file_path: str) -> dict:
        """分析视频内容"""
        # 视频行为分析
        video_analysis = self.video_analyzer.analyze_video(video_file_path)
        
        # 从视频分析结果中获取风险得分
        video_score = video_analysis.get("risk_score", 0.0)
        
        # 由于视频分析没有文本内容，我们使用默认值进行风险评估
        keyword_score = 0.0
        context_score = 0.0
        
        # 风险评估
        risk_assessment = self.risk_assessor.assess_risk(keyword_score, context_score, video_score)
        
        # 整合结果
        result = {
            "video_file": video_file_path,
            "video_analysis": video_analysis,
            "risk_assessment": risk_assessment
        }
        
        return result
    
    def print_result(self, result: dict):
        """打印分析结果"""
        print("\n" + "="*60)
        print("欺凌内容检测结果")
        print("="*60)
        
        if "error" in result:
            print(f"错误: {result['error']}")
            return
        
        if "original_text" in result:
            print(f"\n原始文本: {result['original_text']}")
        
        if "audio_file" in result:
            print(f"音频文件: {result['audio_file']}")
        
        if "video_file" in result:
            print(f"视频文件: {result['video_file']}")
        
        # 打印文本相关分析（如果存在）
        if "keyword_analysis" in result:
            print("\n关键词分析:")
            print(f"  匹配的关键词类别: {list(result['keyword_analysis']['matches'].keys())}")
            for category, words in result['keyword_analysis']['matches'].items():
                print(f"    {category}: {', '.join(words)}")
            print(f"  关键词匹配得分: {result['keyword_analysis']['score']:.2f}")
        
        if "context_analysis" in result:
            print("\n语境分析:")
            print(f"  情感分析: {result['context_analysis']['overall_sentiment']}")
            if result['context_analysis']['overall_matched_patterns']:
                print(f"  匹配的语境模式: {list(result['context_analysis']['overall_matched_patterns'].keys())}")
            print(f"  语境得分: {result['context_analysis']['context_score']:.2f}")
        
        # 打印视频分析（如果存在）
        if "video_analysis" in result:
            print("\n视频分析:")
            print(f"  总帧数: {result['video_analysis']['total_frames']}")
            print(f"  分析帧数: {result['video_analysis']['analyzed_frames']}")
            print(f"  视频风险得分: {result['video_analysis']['risk_score']:.2f}")
            
            if result['video_analysis']['behavior_frequency']:
                print(f"  检测到的行为:")
                for behavior, count in result['video_analysis']['behavior_frequency'].items():
                    # 获取行为的中文描述
                    from config import VIDEO_BEHAVIOR_CATEGORIES
                    behavior_desc = VIDEO_BEHAVIOR_CATEGORIES.get(behavior, behavior)
                    print(f"    {behavior_desc}: {count}次")
        
        print("\n风险评估:")
        print(f"  关键词得分: {result['risk_assessment'].get('keyword_score', 0.0):.2f}")
        print(f"  语境得分: {result['risk_assessment'].get('context_score', 0.0):.2f}")
        print(f"  视频得分: {result['risk_assessment'].get('video_score', 0.0):.2f}")
        print(f"  综合风险分数: {result['risk_assessment']['risk_score']:.2f}")
        print(f"  风险等级: {result['risk_assessment']['risk_level']} ({result['risk_assessment']['risk_description']})")
        print(f"  风险描述: {result['risk_assessment']['risk_details']['description']}")
        print(f"  建议: {result['risk_assessment']['risk_details']['suggestion']}")
        
        print("\n" + "="*60)

def main():
    parser = argparse.ArgumentParser(description='欺凌内容检测系统')
    parser.add_argument('--text', type=str, help='要分析的文本内容')
    parser.add_argument('--audio', type=str, help='要分析的音频文件路径')
    parser.add_argument('--video', type=str, help='要分析的视频文件路径')
    parser.add_argument('--output', type=str, help='输出结果到JSON文件')
    
    args = parser.parse_args()
    
    detector = BullyDetector()
    
    if args.text:
        result = detector.analyze_text(args.text)
    elif args.audio:
        result = detector.analyze_audio(args.audio)
    elif args.video:
        result = detector.analyze_video(args.video)
    else:
        print("请提供要分析的文本(--text)、音频文件(--audio)或视频文件(--video)")
        parser.print_help()
        return
    
    # 打印结果
    detector.print_result(result)
    
    # 输出到JSON文件
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\n结果已保存到: {args.output}")

if __name__ == "__main__":
    main()
