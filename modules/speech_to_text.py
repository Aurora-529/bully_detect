import os
import time
import json
from typing import Optional, Dict
import warnings
import subprocess
from subprocess import TimeoutExpired
import urllib.error
import requests
import zipfile
from pathlib import Path

# 在模块级别禁用所有RuntimeWarning，确保在导入pydub之前应用
warnings.filterwarnings("ignore", category=RuntimeWarning)

import speech_recognition as sr
from pydub import AudioSegment
from pydub.utils import make_chunks

# 配置Vosk模型
VOSK_MODEL_URL = "https://alphacephei.com/vosk/models/vosk-model-small-cn-0.22.zip"
VOSK_MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "vosk_models")
VOSK_MODEL_PATH = os.path.join(VOSK_MODEL_DIR, "vosk-model-small-cn-0.22")

class SpeechToTextConverter:
    def __init__(self, language: str = "zh-CN"):
        self.recognizer = sr.Recognizer()
        self.language = language
        # 初始化 Vosk 模型
        self._init_vosk_model()
    
    def _download_vosk_model(self) -> None:
        """下载 Vosk 模型"""
        try:
            print(f"正在下载 Vosk 模型: {VOSK_MODEL_URL}")
            # 确保模型目录存在
            os.makedirs(VOSK_MODEL_DIR, exist_ok=True)
            
            # 下载模型文件
            response = requests.get(VOSK_MODEL_URL, stream=True, timeout=30)
            response.raise_for_status()
            
            # 获取文件名
            model_zip_path = os.path.join(VOSK_MODEL_DIR, os.path.basename(VOSK_MODEL_URL))
            
            # 保存下载的文件
            with open(model_zip_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
            
            print(f"模型下载完成: {model_zip_path}")
            return model_zip_path
        except Exception as e:
            print(f"下载 Vosk 模型失败: {e}")
            print("请手动下载模型并解压到 vosk_models 目录:")
            print(f"  下载地址: {VOSK_MODEL_URL}")
            print(f"  解压目录: {VOSK_MODEL_DIR}")
            raise
    
    def _extract_vosk_model(self, model_zip_path: str) -> None:
        """解压 Vosk 模型"""
        try:
            print(f"正在解压 Vosk 模型: {model_zip_path}")
            with zipfile.ZipFile(model_zip_path, 'r') as zip_ref:
                zip_ref.extractall(VOSK_MODEL_DIR)
            print(f"模型解压完成: {VOSK_MODEL_PATH}")
        except Exception as e:
            print(f"解压 Vosk 模型失败: {e}")
            raise
    
    def _init_vosk_model(self) -> None:
        """初始化 Vosk 模型"""
        try:
            # 检查模型是否已经存在
            if not os.path.exists(VOSK_MODEL_PATH):
                # 下载并解压模型
                model_zip_path = self._download_vosk_model()
                self._extract_vosk_model(model_zip_path)
                # 删除压缩文件
                os.remove(model_zip_path)
            
            # 导入 vosk 并加载模型
            import vosk
            self.vosk_model = vosk.Model(VOSK_MODEL_PATH)
            print("Vosk 模型初始化成功")
        except Exception as e:
            print(f"初始化 Vosk 模型失败: {e}")
            self.vosk_model = None
        
    def _check_ffmpeg_avconv(self) -> bool:
        """检查ffmpeg或avconv是否存在"""
        def is_command_available(command: str) -> bool:
            """检查命令是否可用"""
            try:
                subprocess.run([command, "-version"], 
                              stdout=subprocess.PIPE, 
                              stderr=subprocess.PIPE, 
                              check=True, 
                              timeout=2)
                return True
            except (subprocess.CalledProcessError, FileNotFoundError, TimeoutExpired):
                return False
        
        # 检查ffmpeg和avconv是否可用
        if is_command_available("ffmpeg") or is_command_available("avconv"):
            return True
        else:
            print("警告: 未找到ffmpeg或avconv工具")
            print("请安装ffmpeg或avconv以使用音频转换功能:")
            print("  Windows: 从https://ffmpeg.org/download.html下载并添加到系统PATH")
            print("  Linux: sudo apt-get install ffmpeg")
            print("  macOS: brew install ffmpeg")
            return False
        
    def _recognize_with_vosk(self, audio_data: sr.AudioData) -> Optional[str]:
        """使用 Vosk 进行离线语音识别"""
        try:
            # 检查 Vosk 模型是否可用
            if not self.vosk_model:
                print("Vosk 模型不可用，无法进行离线语音识别")
                return None
            
            import vosk
            import wave
            import io
            
            # 将 AudioData 转换为 WAV 格式的字节流
            wav_data = io.BytesIO()
            wf = wave.open(wav_data, 'wb')
            wf.setnchannels(1)
            wf.setsampwidth(audio_data.sample_width)
            wf.setframerate(audio_data.sample_rate)
            wf.writeframes(audio_data.get_raw_data())
            wf.close()
            
            # 重置字节流指针
            wav_data.seek(0)
            
            # 使用 Vosk 进行识别
            wf = wave.open(wav_data, "rb")
            rec = vosk.KaldiRecognizer(self.vosk_model, wf.getframerate())
            
            results = []
            while True:
                data = wf.readframes(4000)
                if len(data) == 0:
                    break
                if rec.AcceptWaveform(data):
                    result = json.loads(rec.Result())
                    results.append(result.get("text", ""))
            
            # 获取最终结果
            final_result = json.loads(rec.FinalResult())
            results.append(final_result.get("text", ""))
            
            # 合并所有识别结果
            full_text = " ".join(results).strip()
            return full_text if full_text else None
            
        except Exception as e:
            print(f"Vosk 语音识别失败: {e}")
            return None
    
    def _recognize_with_retry(self, audio_data: sr.AudioData, max_retries: int = 3, timeout_seconds: int = 30) -> Optional[str]:
        """带重试机制的语音识别函数，优先使用离线Vosk引擎"""
        try:
            # 优先使用 Vosk 进行离线语音识别
            print("正在使用离线 Vosk 语音识别...")
            text = self._recognize_with_vosk(audio_data)
            if text:
                print(f"Vosk 语音识别成功: {text}")
                return text
        except Exception as e:
            print(f"Vosk 语音识别失败: {e}")
        
        # 如果 Vosk 识别失败，尝试使用 Google 语音识别（仅作为备用）
        print("正在尝试使用 Google 在线语音识别...")
        for attempt in range(max_retries):
            try:
                # 设置socket超时
                import socket
                socket.setdefaulttimeout(timeout_seconds)
                
                # 使用Google语音识别
                text = self.recognizer.recognize_google(
                    audio_data, 
                    language=self.language
                )
                print(f"Google 语音识别成功: {text}")
                return text
            except sr.RequestError as e:
                if "10060" in str(e) or "timeout" in str(e).lower():
                    if attempt < max_retries - 1:
                        print(f"Google 语音识别超时，正在重试 ({attempt + 1}/{max_retries})...")
                        time.sleep(2)  # 等待2秒后重试
                    else:
                        print(f"Google 语音识别服务请求失败: {e}")
                        print("网络连接超时，可能的原因：")
                        print("  1. 网络连接不稳定或速度慢")
                        print("  2. 防火墙或代理服务器限制了外部连接")
                        print("  3. Google语音识别服务暂时不可用")
                        print("建议解决方案：")
                        print("  - 检查网络连接并重试")
                        print("  - 如果使用公司网络，请联系IT部门解除限制")
                        print("  - 尝试使用更稳定的网络环境")
                        return None
                else:
                    print(f"Google 语音识别服务请求失败: {e}")
                    print("建议检查网络连接或稍后重试")
                    return None
            except urllib.error.URLError as e:
                if hasattr(e, 'reason') and "10060" in str(e.reason):
                    if attempt < max_retries - 1:
                        print(f"Google 网络连接超时，正在重试 ({attempt + 1}/{max_retries})...")
                        time.sleep(2)  # 等待2秒后重试
                    else:
                        print(f"Google 语音识别服务连接失败: {e}")
                        print("网络连接超时，可能的原因：")
                        print("  1. 网络连接不稳定或速度慢")
                        print("  2. 防火墙或代理服务器限制了外部连接")
                        print("  3. Google语音识别服务暂时不可用")
                        print("建议解决方案：")
                        print("  - 检查网络连接并重试")
                        print("  - 如果使用公司网络，请联系IT部门解除限制")
                        print("  - 尝试使用更稳定的网络环境")
                        return None
                else:
                    print(f"Google 语音识别服务连接失败: {e}")
                    print("建议检查网络连接或稍后重试")
                    return None

    def convert_audio_to_text(self, audio_file_path: str) -> Optional[str]:
        """将音频文件转换为文本"""
        try:
            # 检查文件是否存在
            if not os.path.exists(audio_file_path):
                raise FileNotFoundError(f"音频文件不存在: {audio_file_path}")
            
            # 检查ffmpeg或avconv是否存在（如果需要转换格式）
            if not audio_file_path.lower().endswith('.wav'):
                if not self._check_ffmpeg_avconv():
                    return None
            
            # 转换音频格式为WAV（如果不是的话）
            if not audio_file_path.lower().endswith('.wav'):
                audio_file_path = self._convert_to_wav(audio_file_path)
            
            # 读取音频文件
            with sr.AudioFile(audio_file_path) as source:
                audio_data = self.recognizer.record(source)
                
                # 使用带重试机制的语音识别
                text = self._recognize_with_retry(audio_data)
                return text
                
        except sr.UnknownValueError:
            print("无法识别音频内容")
            return None
        except Exception as e:
            print(f"音频转换错误: {e}")
            return None
    
    def _convert_to_wav(self, audio_file_path: str) -> str:
        """将音频文件转换为WAV格式"""
        try:
            # 获取文件名和扩展名
            base_name, _ = os.path.splitext(audio_file_path)
            wav_path = f"{base_name}.wav"
            
            # 转换音频
            audio = AudioSegment.from_file(audio_file_path)
            audio = audio.set_frame_rate(16000)
            audio = audio.set_channels(1)
            audio.export(wav_path, format="wav")
            
            return wav_path
            
        except Exception as e:
            raise Exception(f"音频格式转换失败: {e}")
    
    def convert_large_audio(self, audio_file_path: str, chunk_length_ms: int = 60000) -> Optional[str]:
        """处理大音频文件，分块转换"""
        try:
            # 检查文件是否存在
            if not os.path.exists(audio_file_path):
                raise FileNotFoundError(f"音频文件不存在: {audio_file_path}")
            
            # 检查ffmpeg或avconv是否存在（如果需要转换格式或分块处理）
            if not audio_file_path.lower().endswith('.wav') or chunk_length_ms > 0:
                if not self._check_ffmpeg_avconv():
                    return None
            
            # 转换为WAV格式
            if not audio_file_path.lower().endswith('.wav'):
                audio_file_path = self._convert_to_wav(audio_file_path)
            
            # 加载音频
            audio = AudioSegment.from_wav(audio_file_path)
            
            # 分块处理
            chunks = make_chunks(audio, chunk_length_ms)
            
            full_text = []
            for i, chunk in enumerate(chunks):
                chunk_name = f"chunk{i}.wav"
                chunk.export(chunk_name, format="wav")
                
                with sr.AudioFile(chunk_name) as source:
                    audio_data = self.recognizer.record(source)
                    try:
                        chunk_text = self._recognize_with_retry(audio_data)
                        if chunk_text:
                            full_text.append(chunk_text)
                    except sr.UnknownValueError:
                        continue
                
                # 删除临时文件
                os.remove(chunk_name)
            
            return " ".join(full_text) if full_text else None
            
        except Exception as e:
            print(f"处理大音频文件错误: {e}")
            return None
