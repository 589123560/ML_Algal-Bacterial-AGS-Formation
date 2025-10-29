# Source: Fig4F.ipynb cell 3 (code)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

# 设置全局字体为 Times New Roman
plt.rcParams['font.family'] = 'Times New Roman'

# 加载数据
file_path = r'data3_with_encoded_labels.xlsx'  # 请确保路径正确
df = pd.read_excel(file_path)

# 分离特征和目标变量
X = df.drop(columns=['D_encoded'])
y = df['D_encoded']

# 分割数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 初始化模型
models = {
    'CatBoost': CatBoostClassifier(iterations=15, depth=14, learning_rate=0.8614076757222228, rsm=0.6773508288522174, verbose=0),
    'XGBoost': XGBClassifier(n_estimators=151, max_depth=16, subsample=0.5261508276318083, learning_rate=0.6785879217399742, gamma=0.28628396112515064),
    'Random Forest': RandomForestClassifier(n_estimators=199, max_depth=3, min_samples_split=5, max_features=1),
    'HGBDT': HistGradientBoostingClassifier(max_depth=9, learning_rate=0.7870616087100782, max_iter=627, min_samples_leaf=9)
}

# 存储预测结果
predictions = {}
for name, model in models.items():
    print(f"Training {name}...")
    predictions[name] = model.fit(X_train, y_train).predict(X_test)

# 类别标签
labels = ['Low', 'Medium', 'High']

# 绘制每个模型的混淆矩阵
for model_name, y_pred in predictions.items():
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', cbar=False,
                xticklabels=labels, yticklabels=labels,
                linewidths=0.5, linecolor='gray')
    plt.title(f'{model_name} Predicted Label', fontsize=16)
    plt.xlabel('Predicted label', fontsize=14)
    plt.ylabel('True label', fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.tight_layout()
    
    save_dir = "results"
    os.makedirs(save_dir, exist_ok=True)
    # Use the previously defined function
    png_path = os.path.join(save_dir, f"{model_name}.png")
    tiff_path = os.path.join(save_dir, f"{model_name}.tiff")
    plt.savefig(png_path, dpi=1200, bbox_inches='tight')
    plt.savefig(tiff_path, dpi=1200, bbox_inches='tight')
    plt.show()
