import pyaudio
import numpy as np
import librosa
import os
import wave
import joblib
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 配置
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 22050  # 使用 22050Hz 对语音处理足够，且兼容性好
CHUNK = 1024
RECORD_SECONDS = 0.75  # 每个样本的时长 (秒)
DATA_DIR = "training_data"
MODEL_FILE = "breath_model.bin"

class BreathML:
    def __init__(self):
        self.p = pyaudio.PyAudio()
        
    def get_audio_stream(self):
        return self.p.open(format=FORMAT, channels=CHANNELS,
                           rate=RATE, input=True,
                           frames_per_buffer=CHUNK)

    def extract_features(self, audio_bytes):
        """
        从原生音频字节中提取 MFCC 特征
        """
        # 转换为 float32 (-1.0 到 1.0)
        audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
        audio_np /= 32768.0  # 归一化
        
        # 提取 MFCC 特征 (捕捉声音的纹理)
        # n_mfcc=13 是语音识别的标准配置
        mfccs = librosa.feature.mfcc(y=audio_np, sr=RATE, n_mfcc=13, n_fft=CHUNK)
        
        # 我们取平均值，把时间维度压缩掉，得到一个一维向量作为特征
        return np.mean(mfccs.T, axis=0)

    # ================= 1. 数据收集模式 =================
    def record_samples(self, label, count=20):
        """
        录制特定标签的样本
        """
        if not os.path.exists(DATA_DIR):
            os.makedirs(DATA_DIR)

        stream = self.get_audio_stream()
        print(f"\n准备录制 [{label}] 样本...")
        print("请在看到 '录制中' 时发出对应的声音。")
        time.sleep(1)

        for i in range(count):
            print(f"样本 {i+1}/{count} - 3秒后开始...", end="\r")
            time.sleep(0.5)
            print(f"样本 {i+1}/{count} - 2秒后开始...", end="\r")
            time.sleep(0.5)
            print(f"样本 {i+1}/{count} - 1秒后开始...", end="\r")
            time.sleep(0.5)
            
            print(f"🔴 正在录制 [{label}] ...      ")
            frames = []
            # 录制 RECORD_SECONDS 秒
            for _ in range(0, int(RATE / CHUNK * RECORD_SECONDS)):
                data = stream.read(CHUNK, exception_on_overflow=False)
                frames.append(data)
            
            # 保存文件
            filename = f"{DATA_DIR}/{label}_{int(time.time()*1000)}.wav"
            wf = wave.open(filename, 'wb')
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(self.p.get_sample_size(FORMAT))
            wf.setframerate(RATE)
            wf.writeframes(b''.join(frames))
            wf.close()
            print("✅ 保存成功")
            
        stream.stop_stream()
        stream.close()

    # ================= 2. 模型训练模式 =================
    def train_model(self):
        print("\n正在加载数据并提取特征...")
        X = [] # 特征
        y = [] # 标签 (0: Noise, 1: Inhale, 2: Exhale)
        
        labels_map = {"noise": 0, "inhale": 1, "exhale": 2}
        files = [f for f in os.listdir(DATA_DIR) if f.endswith(".wav")]
        
        if not files:
            print("❌ 没有找到训练数据！请先运行模式 1。")
            return

        for fname in files:
            # 解析文件名获取标签 (例如 inhale_123123.wav)
            label_str = fname.split('_')[0]
            if label_str not in labels_map: continue
            
            path = os.path.join(DATA_DIR, fname)
            
            # 使用 librosa 加载文件
            y_audio, _ = librosa.load(path, sr=RATE)
            
            # 提取特征
            mfcc = librosa.feature.mfcc(y=y_audio, sr=RATE, n_mfcc=13)
            mfcc_mean = np.mean(mfcc.T, axis=0)
            
            X.append(mfcc_mean)
            y.append(labels_map[label_str])

        X = np.array(X)
        y = np.array(y)

        print(f"样本数量: {len(X)}")
        
        # 训练分类器 (随机森林)
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        clf.fit(X, y)
        
        # 保存模型
        joblib.dump(clf, MODEL_FILE)
        print(f"🎉 模型已训练并保存为 {MODEL_FILE}")

    # ================= 3. 实时预测模式 =================
    def run_realtime(self):
        if not os.path.exists(MODEL_FILE):
            print("❌ 未找到模型文件，请先运行模式 2 进行训练。")
            return

        clf = joblib.load(MODEL_FILE)
        stream = self.get_audio_stream()
        
        print("\n🎤 实时检测开始 (按 Ctrl+C 停止)...")
        
        # 缓冲区，用于积累足够的音频进行预测
        buffer_size = int(RATE * RECORD_SECONDS) 
        # 我们每次读取一小块，但积累到 RECORD_SECONDS 长度再预测
        
        labels = ["🔇 环境音/说话", "🌬️ 吸气 (Inhale)", "💨 呼气 (Exhale)"]
        colors = ["\033[90m", "\033[92m", "\033[91m"] # 灰, 绿, 红

        try:
            while True:
                frames = []
                # 读取 RECORD_SECONDS 长度的音频
                for _ in range(0, int(RATE / CHUNK * RECORD_SECONDS)):
                    data = stream.read(CHUNK, exception_on_overflow=False)
                    frames.append(data)
                
                raw_bytes = b''.join(frames)
                
                # 提取特征
                features = self.extract_features(raw_bytes)
                features = features.reshape(1, -1) # 转换为 sklearn 需要的 2D 数组
                
                # 预测
                prediction = clf.predict(features)[0]
                confidence = np.max(clf.predict_proba(features))
                
                # 简单的置信度过滤
                if confidence < 0.5:
                    result_idx = 0 #如果不确定，归为环境音
                else:
                    result_idx = prediction

                # 显示结果
                output = f"\r状态: {colors[result_idx]}{labels[result_idx]}\033[0m (置信度: {confidence:.2f})"
                print(output + " " * 10, end="")

        except KeyboardInterrupt:
            print("\n停止检测。")
        finally:
            stream.stop_stream()
            stream.close()

if __name__ == "__main__":
    app = BreathML()
    
    print("呼吸检测器 (ML版)")
    print("1. 录制数据 (必须先做这个)")
    print("2. 训练模型 (录制完后做这个)")
    print("3. 启动实时检测")
    
    choice = input("请输入选项 (1/2/3): ")
    
    if choice == '1':
        print("\n--- 步骤 1/3: 录制环境噪音 (保持安静) ---")
        app.record_samples("noise", count=15)
        
        print("\n--- 步骤 2/3: 录制吸气 (模拟 '嘶-' 的声音) ---")
        input("按回车键开始录制吸气...")
        app.record_samples("inhale", count=15)
        
        print("\n--- 步骤 3/3: 录制呼气 (对着麦克风吹气) ---")
        input("按回车键开始录制呼气...")
        app.record_samples("exhale", count=15)
        
        print("\n数据收集完成！请重新运行程序并选择选项 2。")
        
    elif choice == '2':
        app.train_model()
        
    elif choice == '3':
        app.run_realtime()