import os
import cv2
from ultralytics import YOLO
from typing import Dict, List, Tuple, Any
import numpy as np
from config import VIDEO_RECOGNITION_CONFIG, VIDEO_BEHAVIOR_CATEGORIES, VIDEO_BEHAVIOR_RISK_WEIGHTS

class VideoAnalyzer:
    def __init__(self, model_path: str = None):
        # 使用配置文件中的模型路径或默认预训练模型
        self.model = YOLO(model_path or VIDEO_RECOGNITION_CONFIG['yolo_model_path'])
        
        # 欺凌相关行为的类别映射
        self.bullying_behavior_categories = VIDEO_BEHAVIOR_CATEGORIES
        
        # 行为风险权重
        self.behavior_risk_weights = VIDEO_BEHAVIOR_RISK_WEIGHTS
        
        # 视频分析配置
        self.analysis_config = {
            'frame_skip': VIDEO_RECOGNITION_CONFIG['frame_skip'],  # 每N帧分析一次，提高效率
            'confidence_threshold': VIDEO_RECOGNITION_CONFIG['confidence_threshold'],  # 检测置信度阈值
            'iou_threshold': VIDEO_RECOGNITION_CONFIG['iou_threshold']  # 重叠区域阈值
        }
        
        # 初始化结果存储
        self.analysis_results = {
            'total_frames': 0,
            'analyzed_frames': 0,
            'behavior_frequency': {},
            'risk_score': 0.0,
            'analysis_summary': []
        }
        
        # 历史帧数据，用于运动分析
        self.history_frames = []
        self.max_history_frames = 5  # 保留最近5帧的历史数据
    
    def analyze_video(self, video_path: str) -> Dict[str, Any]:
        """
        分析视频内容，检测欺凌相关行为
        
        Args:
            video_path: 视频文件路径
            
        Returns:
            视频分析结果字典
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")
        
        # 重置分析结果
        self._reset_results()
        
        # 打开视频文件
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"无法打开视频文件: {video_path}")
        
        # 获取视频基本信息
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.analysis_results['total_frames'] = total_frames
        self.analysis_results['fps'] = fps
        
        frame_count = 0
        analyzed_frame_count = 0
        
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # 每隔frame_skip帧分析一次
                if frame_count % self.analysis_config['frame_skip'] == 0:
                    analyzed_frame_count += 1
                    
                    # 分析当前帧
                    frame_analysis = self._analyze_frame(frame)
                    
                    # 更新分析结果
                    self._update_results(frame_analysis, frame_count)
        
        finally:
            cap.release()
        
        # 计算最终风险得分
        self._calculate_risk_score()
        
        return self.analysis_results
    
    def _analyze_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        分析单帧图像，检测欺凌相关行为
        
        Args:
            frame: 视频帧图像
            
        Returns:
            单帧分析结果
        """
        # 使用YOLO进行目标检测
        results = self.model(frame, 
                           conf=self.analysis_config['confidence_threshold'],
                           iou=self.analysis_config['iou_threshold'])
        
        # 解析检测结果
        detections = []
        for r in results:
            boxes = r.boxes
            for box in boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].tolist()
                
                # 获取类别名称
                cls_name = self.model.names[cls]
                
                detections.append({
                    'class_id': cls,
                    'class_name': cls_name,
                    'confidence': conf,
                    'bbox': xyxy
                })
        
        # 分析行为模式
        frame_behavior = self._detect_behavior_patterns(detections)
        
        return {
            'detections': detections,
            'behavior': frame_behavior
        }
    
    def _detect_behavior_patterns(self, detections: List[Dict]) -> Dict[str, bool]:
        """
        根据检测结果识别欺凌相关行为模式
        
        Args:
            detections: YOLO检测结果列表
            
        Returns:
            识别出的行为模式字典
        """
        # 统计各类别数量
        class_counts = {}
        for det in detections:
            cls_name = det['class_name']
            if cls_name not in class_counts:
                class_counts[cls_name] = 0
            class_counts[cls_name] += 1
        
        # 检测行为模式
        behavior_patterns = {
            'fighting': False,
            'pushing': False,
            'pulling': False,
            'pointing': False,
            'group_surrounding': False,
            'malicious_approaching': False,
            'escaping': False,
            'kicking': False,
            'falling': False,
            'threatening_gesture': False,
            'snatching': False,
            'blocking': False,
            'teasing': False,
            'isolating': False,
            'combined_behavior': False
        }
        
        # 提取人体检测结果
        persons = [det for det in detections if det['class_name'] == 'person']
        hands = [det for det in detections if det['class_name'] in ['hand', 'hand_back', 'fist']]
        
        # 1. 增强的群体包围检测
        if len(persons) >= 3:
            behavior_patterns['group_surrounding'] = self._detect_group_surrounding(persons)
        
        # 2. 肢体冲突检测
        if len(persons) >= 2:
            behavior_patterns['fighting'] = self._detect_fighting(persons)
        
        # 3. 推搡行为检测
        if len(persons) >= 2:
            behavior_patterns['pushing'] = self._detect_pushing(persons)
        
        # 4. 拉扯行为检测
        if len(persons) >= 2:
            behavior_patterns['pulling'] = self._detect_pulling(persons)
        
        # 5. 指手画脚行为检测
        if len(persons) >= 1 and len(hands) >= 1:
            behavior_patterns['pointing'] = self._detect_pointing(persons, hands)
        
        # 6. 恶意接近行为检测
        if len(persons) >= 2:
            behavior_patterns['malicious_approaching'] = self._detect_malicious_approaching(persons)
        
        # 7. 躲避/逃跑行为检测
        if len(persons) >= 1:
            behavior_patterns['escaping'] = self._detect_escaping(persons)
        
        # 8. 踢打行为检测
        if len(persons) >= 1:
            behavior_patterns['kicking'] = self._detect_kicking(persons)
        
        # 9. 跌倒行为检测
        if len(persons) >= 1:
            behavior_patterns['falling'] = self._detect_falling(persons)
        
        # 10. 威胁手势检测
        if len(persons) >= 1 and len(hands) >= 1:
            behavior_patterns['threatening_gesture'] = self._detect_threatening_gesture(persons, hands)
        
        # 11. 抢夺行为检测
        if len(persons) >= 2 and len(hands) >= 1:
            behavior_patterns['snatching'] = self._detect_snatching(persons, hands)
        
        # 12. 围堵行为检测
        if len(persons) >= 2:
            behavior_patterns['blocking'] = self._detect_blocking(persons)
        
        # 13. 嘲笑/侮辱行为检测
        if len(persons) >= 2:
            behavior_patterns['teasing'] = self._detect_teasing(persons)
        
        # 14. 孤立行为检测
        if len(persons) >= 3:
            behavior_patterns['isolating'] = self._detect_isolating(persons)
        
        # 15. 行为组合检测
        behavior_patterns['combined_behavior'] = self._detect_combined_behavior(behavior_patterns)
        
        return behavior_patterns
    
    def _calculate_bbox_area(self, bbox: List[float]) -> float:
        """
        计算边界框的面积
        
        Args:
            bbox: 边界框坐标 [x1, y1, x2, y2]
            
        Returns:
            边界框面积
        """
        x1, y1, x2, y2 = bbox
        return (x2 - x1) * (y2 - y1)
    
    def _calculate_bbox_center(self, bbox: List[float]) -> Tuple[float, float]:
        """
        计算边界框的中心坐标
        
        Args:
            bbox: 边界框坐标 [x1, y1, x2, y2]
            
        Returns:
            中心坐标 (cx, cy)
        """
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)
    
    def _calculate_distance(self, center1: Tuple[float, float], center2: Tuple[float, float]) -> float:
        """
        计算两个中心点之间的距离
        
        Args:
            center1: 第一个中心点坐标 (cx1, cy1)
            center2: 第二个中心点坐标 (cx2, cy2)
            
        Returns:
            两点之间的距离
        """
        cx1, cy1 = center1
        cx2, cy2 = center2
        return ((cx2 - cx1) ** 2 + (cy2 - cy1) ** 2) ** 0.5
    
    def _calculate_iou(self, bbox1: List[float], bbox2: List[float]) -> float:
        """
        计算两个边界框的交并比(IOU)
        
        Args:
            bbox1: 第一个边界框坐标 [x1, y1, x2, y2]
            bbox2: 第二个边界框坐标 [x1, y1, x2, y2]
            
        Returns:
            IOU值
        """
        # 计算交集区域
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        # 确保交集区域有效
        if x2 < x1 or y2 < y1:
            return 0.0
        
        intersection_area = (x2 - x1) * (y2 - y1)
        
        # 计算并集区域
        area1 = self._calculate_bbox_area(bbox1)
        area2 = self._calculate_bbox_area(bbox2)
        union_area = area1 + area2 - intersection_area
        
        # 计算IOU
        return intersection_area / union_area if union_area > 0 else 0.0
    
    def _detect_group_surrounding(self, persons: List[Dict]) -> bool:
        """
        检测群体包围行为
        
        Args:
            persons: 人体检测结果列表
            
        Returns:
            是否检测到群体包围行为
        """
        if len(persons) < 3:
            return False
        
        # 计算所有人的中心点
        centers = [self._calculate_bbox_center(p['bbox']) for p in persons]
        
        # 计算中心点的平均位置
        avg_cx = sum(cx for cx, cy in centers) / len(centers)
        avg_cy = sum(cy for cx, cy in centers) / len(centers)
        avg_center = (avg_cx, avg_cy)
        
        # 计算每个人到平均中心的距离
        distances = [self._calculate_distance(center, avg_center) for center in centers]
        avg_distance = sum(distances) / len(distances)
        
        # 计算距离的标准差
        variance = sum((d - avg_distance) ** 2 for d in distances) / len(distances)
        std_dev = variance ** 0.5
        
        # 如果距离的标准差较小，说明人群聚集
        # 调整阈值，使其更容易检测到群体包围
        return std_dev < avg_distance * 0.8
    
    def _detect_threatening_gesture(self, persons: List[Dict], hands: List[Dict]) -> bool:
        """
        检测威胁手势行为（挥拳、手指指人等）
        
        Args:
            persons: 人体检测结果列表
            hands: 手部检测结果列表
            
        Returns:
            是否检测到威胁手势行为
        """
        for hand in hands:
            # 检测挥拳行为
            if hand['class_name'] == 'fist':
                # 检查拳头是否在人的上半身区域且远离身体中心
                for person in persons:
                    p_bbox = person['bbox']
                    h_bbox = hand['bbox']
                    
                    # 人的上半身区域
                    upper_body_y1 = p_bbox[1]
                    upper_body_y2 = p_bbox[1] + (p_bbox[3] - p_bbox[1]) * 0.7
                    
                    # 检查拳头是否在上半身
                    if upper_body_y1 <= h_bbox[1] <= upper_body_y2 or upper_body_y1 <= h_bbox[3] <= upper_body_y2:
                        # 计算拳头中心与人体中心的距离
                        hand_center = self._calculate_bbox_center(h_bbox)
                        person_center = self._calculate_bbox_center(p_bbox)
                        distance = self._calculate_distance(person_center, hand_center)
                        
                        # 人体宽度
                        person_width = p_bbox[2] - p_bbox[0]
                        
                        # 如果拳头远离身体中心，可能是威胁手势
                        if distance > person_width * 0.5:
                            return True
            
            # 检测手指指人行为
            elif hand['class_name'] == 'hand':
                # 检查手是否指向其他人
                hand_center = self._calculate_bbox_center(hand['bbox'])
                for i, person in enumerate(persons):
                    # 首先检查手属于哪个人
                    p_bbox = person['bbox']
                    p_center = self._calculate_bbox_center(p_bbox)
                    
                    # 检查手是否在人的身体附近
                    hand_person_distance = self._calculate_distance(hand_center, p_center)
                    if hand_person_distance < (p_bbox[3] - p_bbox[1]) * 0.5:
                        # 检查是否指向其他人
                        for j, other_person in enumerate(persons):
                            if i != j:
                                other_center = self._calculate_bbox_center(other_person['bbox'])
                                
                                # 计算手到其他人的向量和手到自己身体的向量
                                hand_to_other = (other_center[0] - hand_center[0], other_center[1] - hand_center[1])
                                hand_to_self = (p_center[0] - hand_center[0], p_center[1] - hand_center[1])
                                
                                # 计算向量长度
                                hand_to_other_len = (hand_to_other[0] ** 2 + hand_to_other[1] ** 2) ** 0.5
                                hand_to_self_len = (hand_to_self[0] ** 2 + hand_to_self[1] ** 2) ** 0.5
                                
                                if hand_to_other_len > 0 and hand_to_self_len > 0:
                                    # 计算向量点积，判断手是否指向其他人
                                    dot_product = hand_to_other[0] * hand_to_self[0] + hand_to_other[1] * hand_to_self[1]
                                    cos_theta = dot_product / (hand_to_other_len * hand_to_self_len)
                                    
                                    # 如果角度接近180度，说明手指向其他人
                                    if cos_theta < -0.6:
                                        return True
        
        return False
    
    def _detect_snatching(self, persons: List[Dict], hands: List[Dict]) -> bool:
        """
        检测抢夺行为
        
        Args:
            persons: 人体检测结果列表
            hands: 手部检测结果列表
            
        Returns:
            是否检测到抢夺行为
        """
        if len(self.history_frames) < 2:
            return False
        
        # 获取当前帧和前一帧
        current_frame = self.history_frames[-1]
        prev_frame = self.history_frames[-2]
        
        # 提取前一帧的手部检测结果
        prev_hands = [det for det in prev_frame['detections'] if det['class_name'] in ['hand', 'hand_back', 'fist']]
        if len(prev_hands) < 1:
            return False
        
        # 计算时间差
        time_diff = current_frame['timestamp'] - prev_frame['timestamp']
        if time_diff <= 0:
            return False
        
        # 分析每只手的位置变化
        for hand in hands:
            # 查找前一帧中对应的手
            current_center = self._calculate_bbox_center(hand['bbox'])
            
            best_match_prev = None
            best_match_dist = float('inf')
            
            for prev_hand in prev_hands:
                prev_center = self._calculate_bbox_center(prev_hand['bbox'])
                dist = self._calculate_distance(current_center, prev_center)
                if dist < best_match_dist:
                    best_match_dist = dist
                    best_match_prev = prev_hand
            
            if best_match_prev is not None:
                # 计算手的移动距离和速度
                move_dist = self._calculate_distance(
                    current_center,
                    self._calculate_bbox_center(best_match_prev['bbox'])
                )
                move_speed = move_dist / time_diff
                
                # 检查手是否从一个人移动到另一个人
                current_hand_person = None
                prev_hand_person = None
                
                # 确定当前帧手属于哪个人
                for person in persons:
                    p_center = self._calculate_bbox_center(person['bbox'])
                    dist = self._calculate_distance(current_center, p_center)
                    if dist < (person['bbox'][3] - person['bbox'][1]) * 0.5:
                        current_hand_person = person
                        break
                
                # 确定前一帧手属于哪个人
                prev_persons = [det for det in prev_frame['detections'] if det['class_name'] == 'person']
                if prev_persons:
                    for prev_person in prev_persons:
                        p_center = self._calculate_bbox_center(prev_person['bbox'])
                        prev_hand_center = self._calculate_bbox_center(best_match_prev['bbox'])
                        dist = self._calculate_distance(prev_hand_center, p_center)
                        if dist < (prev_person['bbox'][3] - prev_person['bbox'][1]) * 0.5:
                            prev_hand_person = prev_person
                            break
                
                # 如果手从一个人移动到另一个人且速度较快，可能是抢夺
                if current_hand_person is not None and prev_hand_person is not None:
                    if current_hand_person != prev_hand_person and move_speed > 50:
                        # 检查是否有身体接触
                        iou = self._calculate_iou(current_hand_person['bbox'], prev_hand_person['bbox'])
                        if iou > 0.1:
                            return True
        
        return False
    
    def _detect_blocking(self, persons: List[Dict]) -> bool:
        """
        检测围堵行为
        
        Args:
            persons: 人体检测结果列表
            
        Returns:
            是否检测到围堵行为
        """
        if len(self.history_frames) < 2:
            return False
        
        # 获取当前帧和前一帧
        current_frame = self.history_frames[-1]
        prev_frame = self.history_frames[-2]
        
        # 提取前一帧的人体检测结果
        prev_persons = [det for det in prev_frame['detections'] if det['class_name'] == 'person']
        if len(prev_persons) < 2:
            return False
        
        # 计算时间差
        time_diff = current_frame['timestamp'] - prev_frame['timestamp']
        if time_diff <= 0:
            return False
        
        # 分析每个人的移动
        for i in range(len(persons)):
            current_person = persons[i]
            current_center = self._calculate_bbox_center(current_person['bbox'])
            
            # 查找前一帧中对应的人
            best_match_prev = None
            best_match_dist = float('inf')
            
            for prev_person in prev_persons:
                prev_center = self._calculate_bbox_center(prev_person['bbox'])
                dist = self._calculate_distance(current_center, prev_center)
                if dist < best_match_dist:
                    best_match_dist = dist
                    best_match_prev = prev_person
            
            if best_match_prev is not None:
                # 计算移动距离和速度
                move_dist = self._calculate_distance(
                    current_center,
                    self._calculate_bbox_center(best_match_prev['bbox'])
                )
                move_speed = move_dist / time_diff
                
                # 如果某人移动缓慢或停止
                if move_speed < 10:
                    # 检查是否有其他人在他前方或周围
                    current_height = current_person['bbox'][3] - current_person['bbox'][1]
                    current_width = current_person['bbox'][2] - current_person['bbox'][0]
                    
                    blocking_count = 0
                    for j in range(len(persons)):
                        if i != j:
                            other_person = persons[j]
                            other_center = self._calculate_bbox_center(other_person['bbox'])
                            
                            # 计算相对位置
                            dx = other_center[0] - current_center[0]
                            dy = other_center[1] - current_center[1]
                            
                            # 如果其他人在前方且距离较近
                            if abs(dx) < current_width * 2 and abs(dy) < current_height * 0.5:
                                blocking_count += 1
                    
                    # 如果有多人在前方，可能是围堵
                    if blocking_count >= 1:
                        return True
        
        return False
    
    def _detect_teasing(self, persons: List[Dict]) -> bool:
        """
        检测嘲笑/侮辱行为
        
        Args:
            persons: 人体检测结果列表
            
        Returns:
            是否检测到嘲笑/侮辱行为
        """
        if len(self.history_frames) < 3:
            return False
        
        # 分析最近3帧的行为模式
        for person in persons:
            # 查找该人在历史帧中的位置
            trajectory = []
            for frame_data in reversed(self.history_frames[-3:]):
                frame_persons = [det for det in frame_data['detections'] if det['class_name'] == 'person']
                
                # 找到最接近当前人的检测结果
                closest_distance = float('inf')
                closest_center = None
                
                for frame_person in frame_persons:
                    frame_center = self._calculate_bbox_center(frame_person['bbox'])
                    current_center = self._calculate_bbox_center(person['bbox'])
                    distance = self._calculate_distance(current_center, frame_center)
                    
                    if distance < closest_distance:
                        closest_distance = distance
                        closest_center = frame_center
                
                if closest_center is not None:
                    trajectory.append({
                        'center': closest_center,
                        'timestamp': frame_data['timestamp']
                    })
            
            # 分析轨迹模式
            if len(trajectory) >= 3:
                # 计算每两帧之间的移动距离
                move_distances = []
                for i in range(1, len(trajectory)):
                    dist = self._calculate_distance(trajectory[i]['center'], trajectory[i-1]['center'])
                    move_distances.append(dist)
                
                # 计算加速度
                accelerations = []
                for i in range(1, len(move_distances)):
                    time_diff = trajectory[i+1]['timestamp'] - trajectory[i]['timestamp']
                    if time_diff > 0:
                        acc = (move_distances[i] - move_distances[i-1]) / time_diff
                        accelerations.append(acc)
                
                # 嘲笑行为特征：快速的前后移动或摇摆
                if len(move_distances) >= 2:
                    # 检查是否有快速的前后移动（加速度变化大）
                    if any(abs(acc) > 100 for acc in accelerations):
                        # 检查是否有其他人在附近
                        current_center = self._calculate_bbox_center(person['bbox'])
                        for other_person in persons:
                            if other_person != person:
                                other_center = self._calculate_bbox_center(other_person['bbox'])
                                distance = self._calculate_distance(current_center, other_center)
                                person_height = person['bbox'][3] - person['bbox'][1]
                                
                                if distance < person_height * 2:
                                    return True
        
        return False
    
    def _detect_isolating(self, persons: List[Dict]) -> bool:
        """
        检测孤立行为
        
        Args:
            persons: 人体检测结果列表
            
        Returns:
            是否检测到孤立行为
        """
        if len(persons) < 3:
            return False
        
        # 计算所有人的中心点
        centers = [self._calculate_bbox_center(p['bbox']) for p in persons]
        
        # 计算每个人之间的距离
        distances = []
        for i in range(len(persons)):
            for j in range(i + 1, len(persons)):
                dist = self._calculate_distance(centers[i], centers[j])
                distances.append((i, j, dist))
        
        # 按照距离排序
        distances.sort(key=lambda x: x[2])
        
        # 检查是否存在一个人与其他人距离较远
        avg_distance = sum(d[2] for d in distances) / len(distances)
        
        for i in range(len(persons)):
            # 计算第i个人与其他人的平均距离
            person_distances = [d[2] for d in distances if d[0] == i or d[1] == i]
            person_avg = sum(person_distances) / len(person_distances)
            
            # 如果某个人的平均距离远大于其他人，说明他被孤立
            if person_avg > avg_distance * 1.5:
                return True
        
        return False
    
    def _detect_combined_behavior(self, behavior_patterns: Dict[str, bool]) -> bool:
        """
        检测多种欺凌行为的组合模式
        
        Args:
            behavior_patterns: 已检测到的行为模式字典
            
        Returns:
            是否检测到行为组合
        """
        # 定义危险的行为组合
        dangerous_combinations = [
            ['group_surrounding', 'threatening_gesture'],
            ['malicious_approaching', 'pushing'],
            ['pushing', 'kicking'],
            ['pulling', 'fighting'],
            ['group_surrounding', 'teasing'],
            ['isolating', 'threatening_gesture'],
            ['malicious_approaching', 'threatening_gesture'],
            ['blocking', 'pushing'],
            ['pushing', 'threatening_gesture'],
            ['group_surrounding', 'pushing'],
            ['fighting', 'kicking'],
            ['fighting', 'pushing'],
            ['blocking', 'threatening_gesture'],
            ['malicious_approaching', 'blocking']
        ]
        
        # 统计已检测到的行为
        detected_behaviors = [behavior for behavior, detected in behavior_patterns.items() if detected]
        
        # 检查是否存在危险组合
        for combination in dangerous_combinations:
            if all(behavior in detected_behaviors for behavior in combination):
                return True
        
        # 检查是否检测到多个行为（≥3种不同的危险行为）
        if len(detected_behaviors) >= 3:
            return True
        
        return False
    
    def _detect_fighting(self, persons: List[Dict]) -> bool:
        """
        检测肢体冲突行为
        
        Args:
            persons: 人体检测结果列表
            
        Returns:
            是否检测到肢体冲突行为
        """
        if len(persons) < 2:
            return False
        
        # 1. 基于当前帧的身体接触检测
        for i in range(len(persons)):
            for j in range(i + 1, len(persons)):
                person1 = persons[i]
                person2 = persons[j]
                
                # 计算IOU
                iou = self._calculate_iou(person1['bbox'], person2['bbox'])
                
                # 计算中心点距离
                center1 = self._calculate_bbox_center(person1['bbox'])
                center2 = self._calculate_bbox_center(person2['bbox'])
                distance = self._calculate_distance(center1, center2)
                
                # 计算平均身高
                height1 = person1['bbox'][3] - person1['bbox'][1]
                height2 = person2['bbox'][3] - person2['bbox'][1]
                avg_height = (height1 + height2) / 2
                
                # 降低IOU阈值，进一步提高检测灵敏度
                if iou > 0.25:
                    # 进一步检查是否有肢体运动（如果有历史数据）
                    if len(self.history_frames) >= 2:
                        # 检查两人的相对位置是否在快速变化
                        prev_frame = self.history_frames[-2]
                        prev_persons = [det for det in prev_frame['detections'] if det['class_name'] == 'person']
                        
                        if len(prev_persons) >= 2:
                            # 找到前一帧中对应的两个人
                            prev_center1 = None
                            prev_center2 = None
                            
                            # 为person1找到最佳匹配
                            min_dist_p1 = float('inf')
                            for prev_person in prev_persons:
                                prev_center = self._calculate_bbox_center(prev_person['bbox'])
                                dist = self._calculate_distance(prev_center, center1)
                                if dist < min_dist_p1:
                                    min_dist_p1 = dist
                                    prev_center1 = prev_center
                            
                            # 为person2找到最佳匹配
                            min_dist_p2 = float('inf')
                            for prev_person in prev_persons:
                                prev_center = self._calculate_bbox_center(prev_person['bbox'])
                                dist = self._calculate_distance(prev_center, center2)
                                if dist < min_dist_p2:
                                    min_dist_p2 = dist
                                    prev_center2 = prev_center
                            
                            if prev_center1 is not None and prev_center2 is not None:
                                # 计算相对位置变化
                                prev_dist = self._calculate_distance(prev_center1, prev_center2)
                                current_dist = distance
                                
                                # 计算两人的移动方向
                                dx1 = center1[0] - prev_center1[0]
                                dy1 = center1[1] - prev_center1[1]
                                dx2 = center2[0] - prev_center2[0]
                                dy2 = center2[1] - prev_center2[1]
                                
                                # 如果距离变化较大或移动方向相反，说明有快速的肢体运动
                                # 降低阈值，提高检测灵敏度
                                if abs(prev_dist - current_dist) > 15 or (dx1 * dx2 < 0 and dy1 * dy2 < 0):
                                    return True
                    else:
                        # 如果没有历史数据，仅基于身体接触判断
                        return True
                
                # 增加身体区域重叠检测
                # 计算两个人体区域的垂直和水平重叠
                overlap_x = max(0, min(person1['bbox'][2], person2['bbox'][2]) - max(person1['bbox'][0], person2['bbox'][0]))
                overlap_y = max(0, min(person1['bbox'][3], person2['bbox'][3]) - max(person1['bbox'][1], person2['bbox'][1]))
                
                # 如果有明显的身体区域重叠，也可能是肢体冲突
                if overlap_x > avg_height * 0.1 or overlap_y > avg_height * 0.1:
                    return True
                
                # 如果两人距离很近但没有明显的IOU重叠，也可能是肢体冲突
                # 放宽距离阈值
                if distance < avg_height * 0.6:
                    # 检查是否有手部检测结果，可能是挥舞手臂等动作
                    if self.history_frames:
                        current_frame = self.history_frames[-1]
                        hands = [det for det in current_frame['detections'] if det['class_name'] in ['hand', 'hand_back', 'fist']]
                        if len(hands) > 0:
                            # 检查手是否在两人之间或附近
                            for hand in hands:
                                hand_center = self._calculate_bbox_center(hand['bbox'])
                                
                                # 计算手到两人中心点的距离
                                dist_to_p1 = self._calculate_distance(hand_center, center1)
                                dist_to_p2 = self._calculate_distance(hand_center, center2)
                                
                                # 放宽手部位置阈值
                                if dist_to_p1 < avg_height * 0.4 or dist_to_p2 < avg_height * 0.4:
                                    return True
        
        # 2. 基于历史帧的快速运动检测（适用于没有明显身体接触的情况）
        if len(self.history_frames) >= 2:
            # 分析最近2帧的运动模式
            current_frame = self.history_frames[-1]
            prev_frame = self.history_frames[-2]
            
            for i in range(len(persons)):
                person = persons[i]
                current_center = self._calculate_bbox_center(person['bbox'])
                current_height = person['bbox'][3] - person['bbox'][1]
                
                # 查找该人在前一帧中的位置
                prev_persons = [det for det in prev_frame['detections'] if det['class_name'] == 'person']
                if len(prev_persons) > 0:
                    closest_distance = float('inf')
                    prev_center = None
                    
                    for prev_person in prev_persons:
                        candidate_center = self._calculate_bbox_center(prev_person['bbox'])
                        dist = self._calculate_distance(current_center, candidate_center)
                        if dist < closest_distance:
                            closest_distance = dist
                            prev_center = candidate_center
                    
                    if prev_center is not None:
                        # 计算移动距离
                        move_dist = self._calculate_distance(current_center, prev_center)
                        
                        # 计算时间差
                        time_diff = current_frame['timestamp'] - prev_frame['timestamp']
                        if time_diff > 0:
                            # 计算移动速度
                            speed = move_dist / time_diff
                            
                            # 检查是否有快速移动
                            if speed > 50:
                                # 检查是否有其他人在附近
                                for j in range(len(persons)):
                                    if i != j:
                                        other_center = self._calculate_bbox_center(persons[j]['bbox'])
                                        dist = self._calculate_distance(current_center, other_center)
                                        
                                        if dist < current_height * 0.7:
                                            return True
        
        return False
    
    def _detect_pushing(self, persons: List[Dict]) -> bool:
        """
        检测推搡行为
        
        Args:
            persons: 人体检测结果列表
            
        Returns:
            是否检测到推搡行为
        """
        if len(persons) < 2:
            return False
        
        # 1. 基于当前帧的身体接触和位置关系检测
        for i in range(len(persons)):
            for j in range(i + 1, len(persons)):
                person1 = persons[i]
                person2 = persons[j]
                
                # 计算边界框高度
                h1 = person1['bbox'][3] - person1['bbox'][1]
                h2 = person2['bbox'][3] - person2['bbox'][1]
                avg_h = (h1 + h2) / 2
                
                # 计算IOU
                iou = self._calculate_iou(person1['bbox'], person2['bbox'])
                
                # 如果IOU大于阈值，说明有身体接触，可能是推搡
                if iou > 0.1:
                    # 进一步检查是否有水平方向的力（如果有历史数据）
                    if len(self.history_frames) >= 2:
                        current_center1 = self._calculate_bbox_center(person1['bbox'])
                        current_center2 = self._calculate_bbox_center(person2['bbox'])
                        
                        prev_frame = self.history_frames[-2]
                        prev_persons = [det for det in prev_frame['detections'] if det['class_name'] == 'person']
                        
                        if len(prev_persons) >= 2:
                            # 找到前一帧中对应的两个人
                            prev_center1 = None
                            prev_center2 = None
                            
                            for prev_person in prev_persons:
                                prev_center = self._calculate_bbox_center(prev_person['bbox'])
                                
                                if prev_center1 is None:
                                    dist = self._calculate_distance(prev_center, current_center1)
                                    if dist < 50:  # 允许一定误差
                                        prev_center1 = prev_center
                                
                                if prev_center2 is None:
                                    dist = self._calculate_distance(prev_center, current_center2)
                                    if dist < 50:  # 允许一定误差
                                        prev_center2 = prev_center
                            
                            if prev_center1 is not None and prev_center2 is not None:
                                # 计算两人的移动方向
                                dx1 = current_center1[0] - prev_center1[0]
                                dx2 = current_center2[0] - prev_center2[0]
                                
                                # 如果两人在水平方向上移动方向相反，可能是推搡
                                if dx1 * dx2 < 0 and (abs(dx1) > 10 or abs(dx2) > 10):
                                    return True
                    else:
                        # 如果没有历史数据，仅基于身体接触判断
                        return True
                
                # 计算水平方向的重叠
                overlap_x = max(0, min(person1['bbox'][2], person2['bbox'][2]) - max(person1['bbox'][0], person2['bbox'][0]))
                
                # 计算中心点距离
                center1 = self._calculate_bbox_center(person1['bbox'])
                center2 = self._calculate_bbox_center(person2['bbox'])
                distance = self._calculate_distance(center1, center2)
                
                # 如果两人距离较近且有水平重叠，可能是推搡
                if distance < avg_h * 0.8 and overlap_x > avg_h * 0.1:
                    # 进一步检查是否有手部动作（如果有手部检测数据）
                    hands = [det for det in self.history_frames[-1]['detections'] if det['class_name'] in ['hand', 'hand_back', 'fist']]
                    if hands:
                        for hand in hands:
                            # 检查手是否在推搡者的手部区域
                            hand_center = self._calculate_bbox_center(hand['bbox'])
                            
                            # 推搡者的手部区域（上半身前侧）
                            p1_upper_body_x1 = person1['bbox'][0]
                            p1_upper_body_x2 = person1['bbox'][2]
                            p1_upper_body_y1 = person1['bbox'][1]
                            p1_upper_body_y2 = person1['bbox'][1] + (person1['bbox'][3] - person1['bbox'][1]) * 0.5
                            
                            # 被推者的身体区域
                            p2_x1 = person2['bbox'][0]
                            p2_x2 = person2['bbox'][2]
                            p2_y1 = person2['bbox'][1]
                            p2_y2 = person2['bbox'][3]
                            
                            # 检查手是否在推搡者的上半身且靠近被推者
                            if (p1_upper_body_x1 <= hand_center[0] <= p1_upper_body_x2 and 
                                p1_upper_body_y1 <= hand_center[1] <= p1_upper_body_y2 and
                                abs(hand_center[0] - p2_x1) < 50):
                                return True
        
        # 2. 基于历史帧的快速水平运动检测
        if len(self.history_frames) >= 2:
            current_frame = self.history_frames[-1]
            prev_frame = self.history_frames[-2]
            
            # 提取前一帧的人体检测结果
            prev_persons = [det for det in prev_frame['detections'] if det['class_name'] == 'person']
            if len(prev_persons) < 2:
                return False
            
            # 分析每对人的相对位置变化
            for i in range(len(persons)):
                current_person = persons[i]
                current_center = self._calculate_bbox_center(current_person['bbox'])
                
                # 查找前一帧中对应的人
                prev_center = None
                for prev_person in prev_persons:
                    candidate_center = self._calculate_bbox_center(prev_person['bbox'])
                    dist = self._calculate_distance(candidate_center, current_center)
                    if dist < 50:  # 允许一定误差
                        prev_center = candidate_center
                        break
                
                if prev_center is not None:
                    # 计算水平和垂直移动距离
                    dx = current_center[0] - prev_center[0]
                    dy = current_center[1] - prev_center[1]
                    
                    # 如果水平移动距离远大于垂直移动距离，说明主要是水平运动
                    if abs(dx) > abs(dy) * 2 and abs(dx) > 30:  # 快速水平移动
                        # 检查是否有其他人在移动方向上
                        for j in range(len(persons)):
                            if i != j:
                                other_person = persons[j]
                                other_center = self._calculate_bbox_center(other_person['bbox'])
                                
                                # 检查是否在移动方向上有其他人
                                if ((dx > 0 and other_center[0] > current_center[0]) or 
                                    (dx < 0 and other_center[0] < current_center[0])):
                                    # 计算距离
                                    dist = self._calculate_distance(current_center, other_center)
                                    if dist < 100:  # 在100像素范围内
                                        return True
        
        return False
    
    def _detect_pulling(self, persons: List[Dict]) -> bool:
        """
        检测拉扯行为
        
        Args:
            persons: 人体检测结果列表
            
        Returns:
            是否检测到拉扯行为
        """
        if len(persons) < 2:
            return False
        
        # 计算平均身高（用于阈值设置）
        avg_h = 0
        for person in persons:
            h = person['bbox'][3] - person['bbox'][1]
            avg_h += h
        avg_h /= len(persons)
        
        # 1. 基于当前帧的快速检测：检查两人是否有紧密接触且位置关系符合拉扯特征
        for i in range(len(persons)):
            for j in range(i + 1, len(persons)):
                person1 = persons[i]
                person2 = persons[j]
                
                # 计算中心点
                center1 = self._calculate_bbox_center(person1['bbox'])
                center2 = self._calculate_bbox_center(person2['bbox'])
                
                # 计算距离
                distance = self._calculate_distance(center1, center2)
                
                # 如果两人距离较近（小于平均身高的0.7倍），可能是拉扯
                if distance < avg_h * 0.7:
                    # 检查是否有身体接触
                    iou = self._calculate_iou(person1['bbox'], person2['bbox'])
                    if iou > 0.05:  # 进一步降低IOU阈值，提高检测灵敏度
                        return True
        
        # 2. 基于历史帧的时间序列分析（如果有足够的历史数据）
        if len(self.history_frames) >= 2:
            # 比较最近两帧的位置变化
            current_frame = self.history_frames[-1]
            prev_frame = self.history_frames[-2]
            
            # 提取前一帧的人体检测结果
            prev_persons = [det for det in prev_frame['detections'] if det['class_name'] == 'person']
            if len(prev_persons) < 2:
                return False
            
            # 分析每对人的相对位置变化
            for i in range(len(persons)):
                for j in range(i + 1, len(persons)):
                    person1 = persons[i]
                    person2 = persons[j]
                    
                    # 计算当前帧中两人的中心和距离
                    center1 = self._calculate_bbox_center(person1['bbox'])
                    center2 = self._calculate_bbox_center(person2['bbox'])
                    current_distance = self._calculate_distance(center1, center2)
                    
                    # 找到两人在前一帧中的对应位置（简化匹配）
                    prev_center1 = None
                    prev_center2 = None
                    
                    # 为person1找到最佳匹配
                    min_dist_p1 = float('inf')
                    for prev_person in prev_persons:
                        prev_center = self._calculate_bbox_center(prev_person['bbox'])
                        dist = self._calculate_distance(prev_center, center1)
                        if dist < min_dist_p1:
                            min_dist_p1 = dist
                            prev_center1 = prev_center
                    
                    # 为person2找到最佳匹配
                    min_dist_p2 = float('inf')
                    for prev_person in prev_persons:
                        prev_center = self._calculate_bbox_center(prev_person['bbox'])
                        dist = self._calculate_distance(prev_center, center2)
                        if dist < min_dist_p2:
                            min_dist_p2 = dist
                            prev_center2 = prev_center
                    
                    if prev_center1 is not None and prev_center2 is not None:
                        # 计算前一帧中两人的距离
                        prev_distance = self._calculate_distance(prev_center1, prev_center2)
                        
                        # 计算两人的移动方向
                        dx1 = center1[0] - prev_center1[0]
                        dy1 = center1[1] - prev_center1[1]
                        dx2 = center2[0] - prev_center2[0]
                        dy2 = center2[1] - prev_center2[1]
                        
                        # 计算移动方向的夹角（点积）
                        dot_product = dx1 * dx2 + dy1 * dy2
                        mag1 = (dx1 ** 2 + dy1 ** 2) ** 0.5
                        mag2 = (dx2 ** 2 + dy2 ** 2) ** 0.5
                        
                        if mag1 > 5 and mag2 > 5:  # 确保两人都在移动
                            cos_theta = dot_product / (mag1 * mag2)
                            
                            # 如果两人距离变化不大但移动方向相反，判断为拉扯
                            # 放宽条件：距离变化从50像素增加到70像素，方向夹角从-0.4放宽到-0.2
                            if abs(prev_distance - current_distance) < 70 and cos_theta < -0.2:
                                return True
        
        return False
    
    def _detect_pointing(self, persons: List[Dict], hands: List[Dict]) -> bool:
        """
        检测指手画脚行为
        
        Args:
            persons: 人体检测结果列表
            hands: 手部检测结果列表
            
        Returns:
            是否检测到指手画脚行为
        """
        for hand in hands:
            # 检查手是否在人的上半身区域
            for person in persons:
                p_bbox = person['bbox']
                h_bbox = hand['bbox']
                
                # 人的上半身区域（放宽范围）
                upper_body_y1 = p_bbox[1]
                upper_body_y2 = p_bbox[1] + (p_bbox[3] - p_bbox[1]) * 0.7  # 扩大上半身范围
                
                # 检查手是否在上半身附近
                hand_center = self._calculate_bbox_center(h_bbox)
                person_center = self._calculate_bbox_center(p_bbox)
                
                # 首先检查手是否与人在同一个人身上（简单的位置检查）
                if abs(hand_center[1] - person_center[1]) < (p_bbox[3] - p_bbox[1]) * 0.5:
                    # 检查手是否远离身体中心
                    distance = self._calculate_distance(person_center, hand_center)
                    
                    # 手的长度估计
                    hand_length = h_bbox[3] - h_bbox[1]
                    person_width = p_bbox[2] - p_bbox[0]
                    
                    # 如果手远离身体中心（放宽条件），可能是指手画脚
                    if distance > max(hand_length * 1.5, person_width * 0.5):
                        return True
        
        return False
    
    def _update_results(self, frame_analysis: Dict, frame_number: int):
        """
        更新分析结果
        
        Args:
            frame_analysis: 单帧分析结果
            frame_number: 当前帧编号
        """
        # 更新分析帧数
        self.analysis_results['analyzed_frames'] += 1
        
        # 更新行为频率
        for behavior, detected in frame_analysis['behavior'].items():
            if detected:
                if behavior not in self.analysis_results['behavior_frequency']:
                    self.analysis_results['behavior_frequency'][behavior] = 0
                self.analysis_results['behavior_frequency'][behavior] += 1
                
                # 添加到分析摘要
                self.analysis_results['analysis_summary'].append({
                    'frame': frame_number,
                    'behavior': behavior,
                    'description': self.bullying_behavior_categories.get(behavior, behavior),
                    'risk_weight': self.behavior_risk_weights.get(behavior, 0.0)
                })
        
        # 保存历史帧数据，用于运动分析
        frame_data = {
            'frame_number': frame_number,
            'detections': frame_analysis['detections'],
            'timestamp': frame_number / self.analysis_results.get('fps', 30)  # 估计时间戳
        }
        self.history_frames.append(frame_data)
        
        # 只保留最近的max_history_frames帧
        if len(self.history_frames) > self.max_history_frames:
            self.history_frames = self.history_frames[-self.max_history_frames:]
    
    def _calculate_risk_score(self):
        """
        计算视频的风险得分
        """
        if self.analysis_results['analyzed_frames'] == 0:
            self.analysis_results['risk_score'] = 0.0
            return
        
        # 根据行为频率和风险权重计算得分
        weighted_score = 0.0
        total_weight = 0.0
        
        for behavior, frequency in self.analysis_results['behavior_frequency'].items():
            weight = self.behavior_risk_weights.get(behavior, 0.0)
            # 计算该行为的频率得分（占分析帧的比例）
            frequency_score = frequency / self.analysis_results['analyzed_frames']
            # 计算加权得分
            weighted_score += frequency_score * weight
            total_weight += weight
        
        # 归一化得分
        if total_weight > 0:
            self.analysis_results['risk_score'] = min(1.0, weighted_score)
        else:
            self.analysis_results['risk_score'] = 0.0
    
    def _reset_results(self):
        """
        重置分析结果
        """
        self.analysis_results = {
            'total_frames': 0,
            'analyzed_frames': 0,
            'behavior_frequency': {},
            'risk_score': 0.0,
            'analysis_summary': []
        }
        # 重置历史帧数据
        self.history_frames = []
    
    def get_video_risk_score(self) -> float:
        """
        获取视频的风险得分
        
        Returns:
            风险得分 (0-1)
        """
        return self.analysis_results['risk_score']
    
    def get_behavior_frequency(self) -> Dict[str, int]:
        """
        获取各行为的出现频率
        
        Returns:
            行为频率字典
        """
        return self.analysis_results['behavior_frequency']
    
    def _detect_malicious_approaching(self, persons: List[Dict]) -> bool:
        """
        检测恶意接近行为
        
        Args:
            persons: 人体检测结果列表
            
        Returns:
            是否检测到恶意接近行为
        """
        if len(persons) < 2 or len(self.history_frames) < 2:
            return False
        
        # 只比较最近两帧的数据
        current_frame = self.history_frames[-1]
        prev_frame = self.history_frames[-2]
        
        # 提取前一帧的人体检测结果
        prev_persons = [det for det in prev_frame['detections'] if det['class_name'] == 'person']
        if len(prev_persons) < 2:
            return False
        
        # 计算时间差
        time_diff = current_frame['timestamp'] - prev_frame['timestamp']
        if time_diff <= 0:
            return False
        
        # 恶意接近检测：查找任意两个人在两帧之间距离快速减小的情况
        # 优化匹配逻辑，确保正确匹配前一帧和当前帧的人员
        for i in range(len(persons)):
            for j in range(i + 1, len(persons)):
                # 获取当前帧中两个人的中心
                p1_current = self._calculate_bbox_center(persons[i]['bbox'])
                p2_current = self._calculate_bbox_center(persons[j]['bbox'])
                
                # 在历史帧中找到对应的两个人
                p1_prev = None
                p2_prev = None
                
                # 为第一个人找最佳匹配
                best_dist_p1 = float('inf')
                for prev_person in prev_persons:
                    prev_center = self._calculate_bbox_center(prev_person['bbox'])
                    dist = self._calculate_distance(p1_current, prev_center)
                    if dist < best_dist_p1:
                        best_dist_p1 = dist
                        p1_prev = prev_person
                
                # 为第二个人找最佳匹配，确保不是同一个人
                best_dist_p2 = float('inf')
                for prev_person in prev_persons:
                    # 跳过已经匹配给第一个人的人
                    if prev_person == p1_prev:
                        continue
                        
                    prev_center = self._calculate_bbox_center(prev_person['bbox'])
                    dist = self._calculate_distance(p2_current, prev_center)
                    if dist < best_dist_p2:
                        best_dist_p2 = dist
                        p2_prev = prev_person
                
                # 确保两个人都找到了匹配
                if p1_prev is not None and p2_prev is not None:
                    # 计算当前距离和前一帧距离
                    current_dist = self._calculate_distance(p1_current, p2_current)
                    prev_dist = self._calculate_distance(
                        self._calculate_bbox_center(p1_prev['bbox']),
                        self._calculate_bbox_center(p2_prev['bbox'])
                    )
                    
                    # 如果距离明显减小，判断为恶意接近
                    if prev_dist > current_dist:
                        distance_change = prev_dist - current_dist
                        speed = distance_change / time_diff
                        
                        # 降低阈值，使其更容易检测到
                        if speed > 10:  # 调整速度阈值，进一步提高灵敏度
                            return True
        
        return False
    
    def _detect_escaping(self, persons: List[Dict]) -> bool:
        """
        检测躲避/逃跑行为
        
        Args:
            persons: 人体检测结果列表
            
        Returns:
            是否检测到躲避/逃跑行为
        """
        # 1. 简单的逃跑检测：基于当前速度（如果有足够的历史数据）
        if len(self.history_frames) >= 2:
            current_frame = self.history_frames[-1]
            prev_frame = self.history_frames[-2]
            
            time_diff = current_frame['timestamp'] - prev_frame['timestamp']
            if time_diff <= 0:
                return False
            
            for person in persons:
                current_center = self._calculate_bbox_center(person['bbox'])
                
                # 查找前一帧中对应的人
                prev_persons = [det for det in prev_frame['detections'] if det['class_name'] == 'person']
                if not prev_persons:
                    continue
                
                best_match_prev = None
                best_match_dist = float('inf')
                
                for prev_person in prev_persons:
                    prev_center = self._calculate_bbox_center(prev_person['bbox'])
                    dist = self._calculate_distance(current_center, prev_center)
                    if dist < best_match_dist:
                        best_match_dist = dist
                        best_match_prev = prev_person
                
                if best_match_prev is not None:
                    # 计算速度
                    distance = self._calculate_distance(
                        current_center,
                        self._calculate_bbox_center(best_match_prev['bbox'])
                    )
                    speed = distance / time_diff
                    
                    # 降低速度阈值，使其更容易检测到
                    if speed > 70:  # 调整速度阈值
                        return True
        
        # 2. 更复杂的轨迹分析（如果有更多历史数据）
        if len(self.history_frames) >= 3:
            for person in persons:
                current_center = self._calculate_bbox_center(person['bbox'])
                
                # 查找该人在历史帧中的位置
                trajectory = []
                for frame_data in reversed(self.history_frames[-3:]):
                    frame_persons = [det for det in frame_data['detections'] if det['class_name'] == 'person']
                    
                    # 找到最接近当前人的检测结果
                    closest_distance = float('inf')
                    closest_center = None
                    
                    for frame_person in frame_persons:
                        frame_center = self._calculate_bbox_center(frame_person['bbox'])
                        distance = self._calculate_distance(current_center, frame_center)
                        
                        if distance < closest_distance:
                            closest_distance = distance
                            closest_center = frame_center
                    
                    if closest_center is not None:
                        trajectory.append({
                            'center': closest_center,
                            'timestamp': frame_data['timestamp']
                        })
                
                # 至少需要3个点才能分析运动
                if len(trajectory) >= 3:
                    # 计算连续帧之间的移动速度
                    speeds = []
                    for i in range(1, len(trajectory)):
                        dist = self._calculate_distance(trajectory[i]['center'], trajectory[i-1]['center'])
                        time_diff = trajectory[i]['timestamp'] - trajectory[i-1]['timestamp']
                        if time_diff > 0:
                            speeds.append(dist / time_diff)
                    
                    # 计算加速度
                    accelerations = []
                    for i in range(1, len(speeds)):
                        time_diff_acc = trajectory[i+1]['timestamp'] - trajectory[i]['timestamp']
                        if time_diff_acc > 0:
                            acc = (speeds[i] - speeds[i-1]) / time_diff_acc
                            accelerations.append(acc)
                    
                    # 如果速度持续增加且最终速度很高，判断为逃跑
                    if speeds:
                        avg_speed = sum(speeds) / len(speeds)
                        # 降低速度阈值
                        if avg_speed > 50:
                            return True
        
        return False
    
    def _detect_kicking(self, persons: List[Dict]) -> bool:
        """
        检测踢打行为
        
        Args:
            persons: 人体检测结果列表
            
        Returns:
            是否检测到踢打行为
        """
        if len(self.history_frames) < 2:
            return False
        
        # 分析腿部位置和身体高度变化
        for person in persons:
            bbox = person['bbox']
            current_center = self._calculate_bbox_center(bbox)
            current_height = bbox[3] - bbox[1]
            
            # 计算人体高度和腿部区域
            # 扩大腿部区域，从60%高度开始（原来70%）
            leg_region_y1 = bbox[1] + current_height * 0.6  # 腿部区域从60%高度开始
            
            # 查找该人在历史帧中的位置和腿部位置
            body_heights = [current_height]
            leg_positions = [{
                'y': bbox[1] + current_height * 0.6,
                'timestamp': self.history_frames[-1]['timestamp']
            }]
            
            # 检查最近2帧的变化
            for frame_data in reversed(self.history_frames[-2:-1]):  # 只需要前一帧数据
                frame_persons = [det for det in frame_data['detections'] if det['class_name'] == 'person']
                
                # 找到最接近当前人的检测结果
                closest_distance = float('inf')
                closest_person = None
                
                for frame_person in frame_persons:
                    frame_center = self._calculate_bbox_center(frame_person['bbox'])
                    distance = self._calculate_distance(current_center, frame_center)
                    
                    if distance < closest_distance:
                        closest_distance = distance
                        closest_person = frame_person
                
                if closest_person is not None and closest_distance < current_height * 0.5:  # 确保匹配正确
                    frame_bbox = closest_person['bbox']
                    frame_height = frame_bbox[3] - frame_bbox[1]
                    body_heights.append(frame_height)
                    
                    leg_positions.append({
                        'y': frame_bbox[1] + frame_height * 0.6,
                        'timestamp': frame_data['timestamp']
                    })
            
            # 分析腿部位置和身体高度变化
            if len(leg_positions) >= 2 and len(body_heights) >= 2:
                # 计算腿部移动距离和速度
                leg_dist = abs(leg_positions[0]['y'] - leg_positions[1]['y'])
                time_diff = leg_positions[0]['timestamp'] - leg_positions[1]['timestamp']
                
                if time_diff > 0:
                    leg_speed = leg_dist / time_diff
                    
                    # 计算身体高度变化
                    height_change = abs(body_heights[0] - body_heights[1])
                    height_change_ratio = height_change / body_heights[1]
                    
                    # 踢打行为特征：
                    # 1. 腿部快速抬起或放下
                    # 2. 身体高度可能会有变化（尤其是当抬起一条腿时）
                    # 放宽阈值：速度从200降低到150，腿部移动距离从0.2倍身高降低到0.15倍身高
                    if (leg_speed > 150 and leg_dist > current_height * 0.15) or height_change_ratio > 0.15:
                        return True
        
        return False
    
    def _detect_falling(self, persons: List[Dict]) -> bool:
        """
        检测跌倒行为
        
        Args:
            persons: 人体检测结果列表
            
        Returns:
            是否检测到跌倒行为
        """
        if len(self.history_frames) < 2:
            return False
        
        for person in persons:
            bbox = person['bbox']
            current_height = bbox[3] - bbox[1]
            current_width = bbox[2] - bbox[0]
            
            # 查找该人在前一帧中的边界框
            prev_frame = self.history_frames[-2]
            prev_persons = [det for det in prev_frame['detections'] if det['class_name'] == 'person']
            
            closest_distance = float('inf')
            prev_bbox = None
            
            for prev_person in prev_persons:
                prev_center = self._calculate_bbox_center(prev_person['bbox'])
                current_center = self._calculate_bbox_center(bbox)
                distance = self._calculate_distance(current_center, prev_center)
                
                if distance < closest_distance:
                    closest_distance = distance
                    prev_bbox = prev_person['bbox']
            
            if prev_bbox is not None:
                # 计算前一帧的高度和宽度
                prev_height = prev_bbox[3] - prev_bbox[1]
                prev_width = prev_bbox[2] - prev_bbox[0]
                
                # 计算高度和宽高比的变化
                height_ratio = current_height / prev_height
                width_ratio = current_width / prev_width
                
                # 如果高度明显降低且宽度增加（人躺下），判断为跌倒
                if height_ratio < 0.7 and width_ratio > 1.3:
                    return True
        
        return False
