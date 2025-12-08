import eventlet  
eventlet.monkey_patch()  # 用于支持 WebSocket 的异步操作  
  
from flask import Flask, render_template_string  
from flask_socketio import SocketIO  
import pyaudio  
import numpy as np  
import librosa  
import joblib  
import threading  
import time  
  
# ================= 配置 (必须与训练代码一致) =================  
FORMAT = pyaudio.paInt16  
CHANNELS = 1  
RATE = 22050  
CHUNK = 1024  
RECORD_SECONDS = 0.75  
MODEL_FILE = "breath_model.bin"  
  
# ================= Flask 设置 =================  
app = Flask(__name__)  
app.config['SECRET_KEY'] = 'secret!'  
socketio = SocketIO(app, async_mode='eventlet')  
  
# 全局变量控制音频线程  
thread = None  
thread_lock = threading.Lock()  
is_running = True  
  
# ================= 核心处理类 (复用你的逻辑) =================  
class BreathProcessor:  
    def __init__(self):  
        self.p = pyaudio.PyAudio()  
        try:  
            self.clf = joblib.load(MODEL_FILE)  
            print(f"✅ 成功加载模型: {MODEL_FILE}")  
        except Exception as e:  
            print(f"❌ 模型加载失败: {e}")  
            self.clf = None  
  
    def get_audio_stream(self):  
        return self.p.open(format=FORMAT, channels=CHANNELS,  
                           rate=RATE, input=True,  
                           frames_per_buffer=CHUNK)  
  
    def extract_features(self, audio_bytes):  
        # 必须与训练时的预处理完全一致  
        audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)  
        audio_np /= 32768.0  
        # 避免完全静音导致的警告  
        if len(audio_np) == 0: return np.zeros(13)  
        mfccs = librosa.feature.mfcc(y=audio_np, sr=RATE, n_mfcc=13, n_fft=CHUNK)  
        return np.mean(mfccs.T, axis=0)  
  
    def predict(self, raw_bytes):  
        if not self.clf: return 0, 0.0  
          
        features = self.extract_features(raw_bytes)  
        features = features.reshape(1, -1)  
          
        prediction = self.clf.predict(features)[0]  
        confidence = np.max(self.clf.predict_proba(features))  
          
        # 简单过滤：置信度低则视为环境音  
        if confidence < 0.5:  
            return 0, confidence  
        return int(prediction), float(confidence)  
  
# ================= 后台音频处理线程 =================  
def background_audio_loop():  
    processor = BreathProcessor()  
    stream = processor.get_audio_stream()  
      
    print("🎤 后台监听已启动...")  
      
    # 定义标签映射  
    LABELS = {0: "Environment", 1: "Inhale", 2: "Exhale"}  
      
    while is_running:  
        frames = []  
        # 录制一段音频  
        for _ in range(0, int(RATE / CHUNK * RECORD_SECONDS)):  
            data = stream.read(CHUNK, exception_on_overflow=False)  
            frames.append(data)  
          
        raw_bytes = b''.join(frames)  
          
        # 预测  
        label_idx, conf = processor.predict(raw_bytes)  
          
        # 发送数据到前端  
        # label_idx: 0=Noise, 1=Inhale, 2=Exhale  
        socketio.emit('breath_update', {  
            'status_code': label_idx,  
            'status_text': LABELS[label_idx],  
            'confidence': conf,  
            'timestamp': time.time()  
        })  
          
        socketio.sleep(0.01) # 让出控制权  
  
    stream.stop_stream()  
    stream.close()  
  
# ================= 前端页面 (HTML/JS/CSS) =================  
# 为了方便，直接嵌入 HTML 字符串。实际项目中通常放在 templates/index.html  
HTML_TEMPLATE = """  
<!DOCTYPE html>  
<html lang="zh">  
<head>  
    <meta charset="UTF-8">  
    <meta name="viewport" content="width=device-width, initial-scale=1.0">  
    <title>AI 呼吸监测系统</title>  
    <script src="https://cdnjs.cloudflare.com/ajax/libs/socket.io/4.0.1/socket.io.js"></script>  
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>  
    <style>  
        body {  
            background-color: #1a1a1a;  
            color: #ffffff;  
            font-family: 'Segoe UI', sans-serif;  
            display: flex;  
            flex-direction: column;  
            align-items: center;  
            height: 100vh;  
            margin: 0;  
            overflow: hidden;  
        }  
        h1 { margin-top: 20px; font-weight: 300; }  
          
        /* 呼吸圆圈可视化 */  
        .visualizer-container {  
            position: relative;  
            width: 300px;  
            height: 300px;  
            display: flex;  
            justify-content: center;  
            align-items: center;  
            margin: 40px 0;  
        }  
          
        .lung-circle {  
            width: 150px;  
            height: 150px;  
            border-radius: 50%;  
            background: #444;  
            box-shadow: 0 0 30px rgba(0,0,0,0.5);  
            transition: all 0.8s cubic-bezier(0.4, 0.0, 0.2, 1); /* 平滑过渡 */  
            display: flex;  
            justify-content: center;  
            align-items: center;  
            font-size: 24px;  
            font-weight: bold;  
            color: rgba(255,255,255,0.8);  
            position: relative;  
            z-index: 2;  
        }  
  
        /* 呼吸光晕效果 */  
        .lung-glow {  
            position: absolute;  
            top: 50%; left: 50%;  
            transform: translate(-50%, -50%);  
            width: 150px; height: 150px;  
            border-radius: 50%;  
            opacity: 0.3;  
            transition: all 0.8s ease;  
            z-index: 1;  
        }  
  
        /* 状态样式类 */  
        .state-noise .lung-circle {   
            transform: scale(1);   
            background: #555;   
            border: 2px solid #777;  
        }  
          
        .state-inhale .lung-circle {   
            transform: scale(1.6); /* 吸气变大 */  
            background: #2ecc71;   /* 绿色 */  
            box-shadow: 0 0 50px #2ecc71;  
        }  
        .state-inhale .lung-glow {  
            width: 300px; height: 300px;  
            background: #2ecc71;  
        }  
  
        .state-exhale .lung-circle {   
            transform: scale(0.8); /* 呼气变小 */  
            background: #e74c3c;   /* 红色 */  
            box-shadow: 0 0 50px #e74c3c;  
        }  
        .state-exhale .lung-glow {  
            width: 100px; height: 100px;  
            background: #e74c3c;  
        }  
  
        /* 状态文本和图表 */  
        .status-panel {  
            text-align: center;  
            margin-bottom: 20px;  
        }  
        .status-text { font-size: 1.5rem; margin-bottom: 5px; }  
        .conf-text { font-size: 0.9rem; color: #888; }  
          
        .chart-container {  
            width: 80%;  
            max-width: 800px;  
            height: 150px;  
        }  
    </style>  
</head>  
<body>  
  
    <h1>AI 呼吸监测面板</h1>  
  
    <div id="visualizer" class="visualizer-container state-noise">  
        <div class="lung-glow"></div>  
        <div class="lung-circle">  
            <span id="circle-text">Detecting</span>  
        </div>  
    </div>  
  
    <div class="status-panel">  
        <div id="status-display" class="status-text">等待数据...</div>  
        <div id="conf-display" class="conf-text">置信度: -</div>  
    </div>  
  
    <div class="chart-container">  
        <canvas id="breathChart"></canvas>  
    </div>  
  
    <script>  
        const socket = io();  
        const visualizer = document.getElementById('visualizer');  
        const circleText = document.getElementById('circle-text');  
        const statusDisplay = document.getElementById('status-display');  
        const confDisplay = document.getElementById('conf-display');  
  
        // 初始化图表  
        const ctx = document.getElementById('breathChart').getContext('2d');  
        const chartData = {  
            labels: Array(20).fill(''),  
            datasets: [{  
                label: '呼吸状态 (1=吸, -1=呼, 0=噪)',  
                data: Array(20).fill(0),  
                borderColor: '#3498db',  
                borderWidth: 2,  
                tension: 0.4,  
                pointRadius: 0,  
                fill: true,  
                backgroundColor: 'rgba(52, 152, 219, 0.1)'  
            }]  
        };  
        const breathChart = new Chart(ctx, {  
            type: 'line',  
            data: chartData,  
            options: {  
                responsive: true,  
                maintainAspectRatio: false,  
                scales: {  
                    y: { min: -1.5, max: 1.5, display: false },  
                    x: { display: false }  
                },  
                animation: false,  
                plugins: { legend: { display: false } }  
            }  
        });  
  
        socket.on('breath_update', function(data) {  
            // 1. 更新文本  
            statusDisplay.innerText = data.status_text;  
            confDisplay.innerText = `置信度: ${(data.confidence * 100).toFixed(1)}%`;  
  
            // 2. 更新视觉圆圈 (CSS 类切换)  
            visualizer.classList.remove('state-noise', 'state-inhale', 'state-exhale');  
              
            let chartValue = 0;  
  
            if (data.status_code === 1) {  
                // 吸气  
                visualizer.classList.add('state-inhale');  
                circleText.innerText = "吸";  
                chartValue = 1;  
            } else if (data.status_code === 2) {  
                // 呼气  
                visualizer.classList.add('state-exhale');  
                circleText.innerText = "呼";  
                chartValue = -1;  
            } else {  
                // 环境音  
                visualizer.classList.add('state-noise');  
                circleText.innerText = "---";  
                chartValue = 0;  
            }  
  
            // 3. 更新图表  
            chartData.datasets[0].data.shift();  
            chartData.datasets[0].data.push(chartValue);  
              
            // 动态改变图表颜色  
            if(chartValue === 1) chartData.datasets[0].borderColor = '#2ecc71';  
            else if(chartValue === -1) chartData.datasets[0].borderColor = '#e74c3c';  
            else chartData.datasets[0].borderColor = '#7f8c8d';  
  
            breathChart.update();  
        });  
    </script>  
</body>  
</html>  
"""  
  
@app.route('/')  
def index():  
    return render_template_string(HTML_TEMPLATE)  
  
@socketio.on('connect')  
def handle_connect():  
    global thread  
    with thread_lock:  
        if thread is None:  
            thread = socketio.start_background_task(background_audio_loop)  
    print("Client connected")  
  
if __name__ == '__main__':  
    print("🚀 服务器启动中...")  
    print("👉 请在浏览器访问: http://127.0.0.1:5000")  
    socketio.run(app, debug=True, port=5000)  
