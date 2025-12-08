# BreathDetection-ml

基于机器学习的实时呼吸检测系统，通过音频分析识别用户的吸气和呼气动作。

## 项目描述

BreathDetection-ml 是一个智能呼吸监测系统，利用机器学习技术分析麦克风输入的音频信号，实时检测用户的呼吸模式（吸气/呼气）。该系统结合了音频特征提取（MFCC）、随机森林分类算法和实时可视化界面，为呼吸训练、冥想辅助或健康监测提供技术支持。

### 核心功能
- **数据收集**：录制环境噪音、吸气和呼气样本用于模型训练
- **模型训练**：使用随机森林算法训练呼吸检测模型
- **实时检测**：通过麦克风实时分析音频并分类呼吸状态
- **可视化界面**：Web界面实时显示呼吸状态和可视化图表

## 系统架构

```
BreathDetection-ml/
├── breath_ml.py          # 机器学习核心模块（数据收集、训练、预测）
├── breath_UI.py          # Web界面服务器（Flask + WebSocket）
├── breath_model.bin      # 训练好的模型文件（需自行训练生成）
└── training_data/        # 训练数据目录（WAV格式音频样本）
```

## 安装要求

### 系统依赖
- Python 3.7+
- 麦克风设备

### Python依赖
```bash
pip install pyaudio numpy librosa scikit-learn joblib flask flask-socketio eventlet
```

### 各平台安装说明

#### Windows
```bash
# 安装 PyAudio（可能需要先安装 Microsoft Visual C++ Build Tools）
pip install pipwin
pipwin install pyaudio
pip install numpy librosa scikit-learn joblib flask flask-socketio eventlet
```

#### macOS
```bash
# 使用 Homebrew 安装 portaudio
brew install portaudio
pip install pyaudio numpy librosa scikit-learn joblib flask flask-socketio eventlet
```

#### Linux (Ubuntu/Debian)
```bash
# 安装系统依赖
sudo apt-get install portaudio19-dev python3-pyaudio
pip install pyaudio numpy librosa scikit-learn joblib flask flask-socketio eventlet
```

## 快速开始

### 1. 数据收集（首次使用必须执行）
```bash
python breath_ml.py
```
选择选项 `1`，按照提示录制：
- 环境噪音（保持安静）
- 吸气声音（模拟"嘶-"的声音）
- 呼气声音（对着麦克风吹气）

### 2. 模型训练
```bash
python breath_ml.py
```
选择选项 `2`，系统将使用录制的数据训练机器学习模型。

### 3. 启动实时检测
#### 命令行模式：
```bash
python breath_ml.py
```
选择选项 `3`，开始实时音频检测。

#### Web界面模式：
```bash
python breath_UI.py
```
访问 http://127.0.0.1:5000 查看可视化界面。

## 详细使用指南

### 数据收集模式
系统会引导您完成三个步骤的录音：
1. **环境噪音**：录制15个样本，用于建立背景噪音基准
2. **吸气声音**：录制15个样本，模拟吸气时的"嘶-"声
3. **呼气声音**：录制15个样本，对着麦克风吹气

**提示**：确保在安静环境中录制，每次录音时保持一致的音量。

### 模型训练
- 使用随机森林分类器（100棵决策树）
- 提取13维MFCC（梅尔频率倒谱系数）特征
- 自动划分训练集和测试集
- 训练完成后保存为 `breath_model.bin`

### 实时检测
#### 命令行输出：
- 🔇 环境音/说话（灰色）
- 🌬️ 吸气 (Inhale)（绿色）
- 💨 呼气 (Exhale)（红色）

#### Web界面功能：
- 实时呼吸状态可视化（圆圈动画）
- 呼吸状态图表（时间序列）
- 置信度显示
- 响应式设计，支持移动设备

## 技术细节

### 音频处理参数
- 采样率：22050 Hz
- 声道数：1（单声道）
- 位深度：16位
- 帧大小：1024样本
- 分析窗口：0.75秒

### 特征提取
- MFCC（梅尔频率倒谱系数）：13维
- 时间维度压缩：取平均值
- 归一化：16位整数转浮点（-1.0到1.0）

### 机器学习模型
- 算法：随机森林分类器
- 树数量：100
- 特征：13维MFCC均值
- 类别：环境噪音(0)、吸气(1)、呼气(2)
- 置信度阈值：0.5

## 项目结构说明

### breath_ml.py
```python
class BreathML:
    def record_samples(label, count=20)    # 数据收集
    def train_model()                      # 模型训练
    def run_realtime()                     # 实时预测
```

### breath_UI.py
- Flask Web服务器（端口5000）
- WebSocket实时通信
- 前端可视化（HTML/CSS/JavaScript）
- Chart.js实时图表

## 应用场景

1. **冥想与呼吸训练**：帮助用户掌握正确的呼吸节奏
2. **健康监测**：监测呼吸频率和模式变化
3. **语音辅助应用**：区分呼吸和语音信号
4. **游戏控制**：通过呼吸控制游戏交互
5. **无障碍技术**：为行动不便用户提供呼吸控制接口

## 性能优化建议

1. **环境优化**：
   - 在安静环境中使用
   - 避免风扇、空调等持续噪音
   - 麦克风距离嘴部10-20厘米

2. **模型优化**：
   - 增加训练数据量（建议每个类别50+样本）
   - 调整MFCC参数（n_mfcc=20-40）
   - 尝试其他分类器（SVM、神经网络）

3. **实时性优化**：
   - 调整RECORD_SECONDS（0.5-1.0秒）
   - 优化特征提取算法
   - 使用GPU加速（如可用）

## 故障排除

### 常见问题

1. **PyAudio安装失败**
   - Windows：使用`pipwin install pyaudio`
   - macOS：先安装`portaudio`：`brew install portaudio`
   - Linux：`sudo apt-get install portaudio19-dev`

2. **没有检测到麦克风**
   - 检查麦克风权限
   - 验证麦克风是否被其他程序占用
   - 尝试降低采样率（16000 Hz）

3. **模型准确率低**
   - 重新录制训练数据
   - 增加每个类别的样本数量
   - 确保录音质量（清晰、无干扰）

4. **Web界面无法连接**
   - 检查防火墙设置
   - 确保端口5000未被占用
   - 验证所有依赖已正确安装

### 调试模式
在代码中添加调试输出：
```python
# 在breath_ml.py中启用详细日志
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 扩展开发

### 添加新呼吸模式
1. 在`record_samples`中添加新标签
2. 更新`labels_map`字典
3. 重新训练模型
4. 更新UI显示逻辑

### 集成其他传感器
- 添加心率传感器数据
- 结合摄像头面部识别
- 连接智能手环数据

### 部署到生产环境
1. 使用Gunicorn或uWSGI替代开发服务器
2. 添加用户认证系统
3. 实现数据持久化（数据库）
4. 添加移动端应用

## 贡献指南

欢迎提交Issue和Pull Request！

1. Fork本仓库
2. 创建功能分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启Pull Request

## 许可证

本项目采用MIT许可证 - 查看 [LICENSE](LICENSE) 文件了解详情

## 致谢

- [librosa](https://librosa.org/) - 音频和音乐分析库
- [scikit-learn](https://scikit-learn.org/) - 机器学习库
- [Flask](https://flask.palletsprojects.com/) - Web框架
- [Chart.js](https://www.chartjs.org/) - 数据可视化库

## 联系方式

如有问题或建议，请通过以下方式联系：
- 提交GitHub Issue
- 发送邮件至项目维护者

---

**提示**：首次使用请务必按照"快速开始"步骤操作，先收集数据再训练模型，最后进行实时检测。

**健康声明**：本工具仅供技术演示和呼吸训练辅助使用，不能替代专业医疗设备。如有健康问题，请咨询专业医生。
