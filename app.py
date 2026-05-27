import os
import sys
import torch
from flask import Flask, request, render_template_string, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import numpy as np
from PIL import Image
import time

# 添加当前目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model import get_model
from data import preprocess_image, CLASS_NAMES, NUM_CLASSES

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'

# 创建上传目录
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# 全局变量，加载模型
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = None
model_path = './checkpoints/best_model.pth'

def load_model():
    """
    加载预训练模型
    """
    global model
    if model is None:
        print(f"Loading model from {model_path}...")
        model = get_model(num_classes=NUM_CLASSES, pretrained=False)
        
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            print("Model loaded successfully!")
        else:
            print("Warning: No pretrained model found. Please train the model first.")
        
        model = model.to(device)
        model.eval()
    return model

# HTML模板
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>樱花分类识别系统</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Microsoft YaHei', sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 1200px;
            margin: 0 auto;
        }
        
        .header {
            text-align: center;
            color: white;
            margin-bottom: 30px;
        }
        
        .header h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }
        
        .header p {
            font-size: 1.1em;
            opacity: 0.9;
        }
        
        .main-card {
            background: white;
            border-radius: 20px;
            padding: 30px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            margin-bottom: 20px;
        }
        
        .upload-area {
            border: 3px dashed #667eea;
            border-radius: 15px;
            padding: 40px;
            text-align: center;
            cursor: pointer;
            transition: all 0.3s ease;
            margin-bottom: 20px;
        }
        
        .upload-area:hover {
            border-color: #764ba2;
            background: #f8f9ff;
        }
        
        .upload-area.dragover {
            border-color: #4CAF50;
            background: #e8f5e8;
        }
        
        .upload-icon {
            font-size: 4em;
            color: #667eea;
            margin-bottom: 15px;
        }
        
        .upload-text {
            font-size: 1.2em;
            color: #666;
            margin-bottom: 15px;
        }
        
        #file-input {
            display: none;
        }
        
        .btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 12px 30px;
            border-radius: 25px;
            font-size: 1.1em;
            cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
        }
        
        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 20px rgba(102, 126, 234, 0.3);
        }
        
        .btn:disabled {
            opacity: 0.6;
            cursor: not-allowed;
            transform: none;
        }
        
        .preview-area {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
            gap: 20px;
            margin-top: 20px;
        }
        
        .preview-item {
            position: relative;
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        }
        
        .preview-item img {
            width: 100%;
            height: 200px;
            object-fit: cover;
        }
        
        .result-overlay {
            position: absolute;
            bottom: 0;
            left: 0;
            right: 0;
            background: linear-gradient(transparent, rgba(0,0,0,0.8));
            color: white;
            padding: 10px;
            font-size: 0.9em;
        }
        
        .loading {
            text-align: center;
            padding: 40px;
            color: #666;
        }
        
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto 15px;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        .classes-info {
            margin-top: 20px;
            padding: 20px;
            background: #f8f9fa;
            border-radius: 10px;
        }
        
        .classes-info h3 {
            margin-bottom: 15px;
            color: #333;
        }
        
        .class-tags {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
        }
        
        .class-tag {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 8px 16px;
            border-radius: 20px;
            font-size: 0.9em;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🌸 樱花分类识别系统</h1>
            <p>基于深度学习的樱花品种自动识别，支持5种常见樱花品种</p>
        </div>
        
        <div class="main-card">
            <div class="upload-area" id="upload-area">
                <div class="upload-icon">📷</div>
                <div class="upload-text">点击或拖拽上传樱花图片</div>
                <button class="btn" onclick="document.getElementById('file-input').click()">选择图片</button>
                <input type="file" id="file-input" accept="image/*" multiple>
            </div>
            
            <div id="preview-area" class="preview-area" style="display: none;"></div>
            
            <div id="loading" class="loading" style="display: none;">
                <div class="spinner"></div>
                <div>正在识别中，请稍候...</div>
            </div>
        </div>
        
        <div class="main-card classes-info">
            <h3>支持识别的樱花品种</h3>
            <div class="class-tags">
                {% for class in classes %}
                <span class="class-tag">{{ class }}</span>
                {% endfor %}
            </div>
        </div>
    </div>
    
    <script>
        const uploadArea = document.getElementById('upload-area');
        const fileInput = document.getElementById('file-input');
        const previewArea = document.getElementById('preview-area');
        const loading = document.getElementById('loading');
        
        let files = [];
        
        // 点击上传
        uploadArea.addEventListener('click', () => {
            fileInput.click();
        });
        
        // 拖拽上传
        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.classList.add('dragover');
        });
        
        uploadArea.addEventListener('dragleave', () => {
            uploadArea.classList.remove('dragover');
        });
        
        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
            handleFiles(e.dataTransfer.files);
        });
        
        // 文件选择
        fileInput.addEventListener('change', (e) => {
            handleFiles(e.target.files);
        });
        
        function handleFiles(selectedFiles) {
            files = Array.from(selectedFiles);
            previewArea.innerHTML = '';
            previewArea.style.display = 'grid';
            
            files.forEach((file, index) => {
                if (file.type.startsWith('image/')) {
                    const reader = new FileReader();
                    reader.onload = (e) => {
                        const item = document.createElement('div');
                        item.className = 'preview-item';
                        item.innerHTML = `
                            <img src="${e.target.result}" alt="Preview">
                            <div class="result-overlay">
                                <div>${file.name}</div>
                                <div>等待识别...</div>
                            </div>
                        `;
                        previewArea.appendChild(item);
                    };
                    reader.readAsDataURL(file);
                }
            });
            
            // 自动开始识别
            startRecognition();
        }
        
        async function startRecognition() {
            loading.style.display = 'block';
            
            const formData = new FormData();
            files.forEach(file => {
                formData.append('images', file);
            });
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    body: formData
                });
                
                const results = await response.json();
                
                // 更新结果
                const items = previewArea.querySelectorAll('.preview-item');
                results.forEach((result, index) => {
                    if (items[index]) {
                        const overlay = items[index].querySelector('.result-overlay');
                        overlay.innerHTML = `
                            <div>${result.filename}</div>
                            <div><strong>${result.class_name}</strong></div>
                            <div>置信度: ${result.confidence.toFixed(2)}%</div>
                        `;
                    }
                });
                
            } catch (error) {
                alert('识别失败: ' + error.message);
            } finally {
                loading.style.display = 'none';
            }
        }
    </script>
</body>
</html>
'''

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE, classes=CLASS_NAMES)

@app.route('/predict', methods=['POST'])
def predict():
    # 确保模型已加载
    load_model()
    
    if 'images' not in request.files:
        return jsonify({'error': 'No images uploaded'}), 400
    
    files = request.files.getlist('images')
    results = []
    
    for file in files:
        if file.filename == '':
            continue
        
        if file and file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            # 保存临时文件
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            try:
                # 预处理和预测
                image = preprocess_image(filepath).to(device)
                
                with torch.no_grad():
                    outputs = model(image)
                    probabilities = torch.nn.functional.softmax(outputs, dim=1)
                    confidence, predicted = probabilities.max(1)
                
                class_name = CLASS_NAMES[predicted.item()]
                confidence = confidence.item() * 100
                
                results.append({
                    'filename': filename,
                    'class_name': class_name,
                    'confidence': confidence
                })
                
            except Exception as e:
                results.append({
                    'filename': filename,
                    'error': str(e)
                })
    
    return jsonify(results)

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    print("Starting Sakura Classification Web System...")
    print(f"Device: {device}")
    print("Access the system at: http://localhost:5000")
    
    # 预加载模型
    load_model()
    
    app.run(host='0.0.0.0', port=5000, debug=False)
