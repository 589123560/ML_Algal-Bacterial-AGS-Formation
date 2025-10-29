from flask import Flask, request, jsonify, send_from_directory
import numpy as np
import joblib
import os

app = Flask(__name__, static_folder='static')

# Preload all models
REGRESSION_MODEL_PATHS = {
    'Random Forest': 'models/Random Forest_model.pkl',
    'HGBDT': 'models/HGBDT_model.pkl',
    'XGBoost': 'models/XGBoost_model.pkl',
    'CatBoost': 'models/CatBoost_model.pkl',
}
CLASSIFICATION_MODEL_PATHS = {
    'Random Forest': 'models/RandomForest_model_class.pkl',
    'HGBDT': 'models/HGBDT_model_class.pkl',
    'XGBoost': 'models/XGBoost_model_class.pkl',
    'CatBoost': 'models/CatBoost_model_class.pkl',
}
MODELS = {
    'regression': {},
    'classification': {}
}
for name, path in REGRESSION_MODEL_PATHS.items():
    MODELS['regression'][name] = joblib.load(path)
for name, path in CLASSIFICATION_MODEL_PATHS.items():
    MODELS['classification'][name] = joblib.load(path)

# 加载归一化模型
scaler_X = joblib.load('models/scaler_X.pkl')
scaler_y = joblib.load('models/scaler_y.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    features = [
        data.get('MLSS'),
        data.get('Total Chl'),
        data.get('COD remove'),
        data.get('NH4+-N remove'),
        data.get('PN/PS'),
        data.get('EPS'),
        data.get('SVI30'),
        data.get('PN'),
        data.get('PS'),
    ]
    model_name = data.get('model')
    task_type = data.get('task_type')  # 'regression' or 'classification'
    if task_type not in MODELS:
        return jsonify({'error': 'Task type does not exist'}), 400
    if model_name not in MODELS[task_type]:
        return jsonify({'error': 'Model does not exist'}), 400
    model = MODELS[task_type][model_name]
    try:
        X = np.array([features], dtype=float)
        X_scaled = scaler_X.transform(X)
        if task_type == 'regression':
            pred = model.predict(X_scaled)
            pred_real = scaler_y.inverse_transform([[pred[0]]])[0][0]
            return jsonify({'result': float(pred_real)})
        elif task_type == 'classification':
            pred = model.predict(X_scaled)
            return jsonify({'result': int(pred[0])})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/<path:path>')
def static_proxy(path):
    return send_from_directory(app.static_folder, path)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True) 