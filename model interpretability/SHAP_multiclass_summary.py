# Source: Fig4F.ipynb cell 1 (code)
import os
import pandas as pd
import shap
import xgboost as xgb
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier

plt.rcParams['font.family'] = 'Times New Roman'
# 加载数据
file_path = r'data3_with_encoded_labels.xlsx'  # 请确保这里的路径指向正确的文件位置
df = pd.read_excel(file_path)

# 分离特征 (X) 和目标变量 (y)
X = df.drop(columns=['D_encoded'])  # 特征列
y = df['D_encoded']  # 目标变量 D_encodedc:\Users\honor\Desktop\化学\补充5\data3_with_encoded_labels.xlsx

# 特征和目标变量归一化
scaler_X = MinMaxScaler()
X_scaled = scaler_X.fit_transform(X)

# 拆分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# 定义一个函数来计算并可视化 SHAP 值
def plot_shap_values(model, X_test, model_name):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # 查看 SHAP 值的维度，确保是 (样本数, 特征数)
    print(f"{model_name} shap_values[0].shape: {shap_values[0].shape}")
    
    # 对每个类别的 SHAP 值按特征维度求和
    shap_values_total_low = np.sum(np.abs(shap_values[0]), axis=1)
    shap_values_total_medium = np.sum(np.abs(shap_values[1]), axis=1)
    shap_values_total_high = np.sum(np.abs(shap_values[2]), axis=1)

    # 将 SHAP 值数据整理为 DataFrame
    shap_df = pd.DataFrame({
        'Feature': X.columns,
        f'{model_name} Low SHAP Value': shap_values_total_low,
        f'{model_name} Medium SHAP Value': shap_values_total_medium,
        f'{model_name} High SHAP Value': shap_values_total_high
    })

    # 获取按 SHAP 值总和排序的特征名
    total_shap_values = shap_values_total_low + shap_values_total_medium + shap_values_total_high
    sorted_indices = np.argsort(total_shap_values)
    sorted_features = X.columns[sorted_indices]

    # 排序后的 SHAP 值
    sorted_shap_values_low = shap_values_total_low[sorted_indices]
    sorted_shap_values_medium = shap_values_total_medium[sorted_indices]
    sorted_shap_values_high = shap_values_total_high[sorted_indices]

    # 绘制堆叠条形图
    plt.figure(figsize=(10, 6))

    plt.barh(sorted_features, sorted_shap_values_low, color='blue', label='Low', alpha=0.7)
    plt.barh(sorted_features, sorted_shap_values_medium, left=sorted_shap_values_low, color='purple', label='Medium', alpha=0.7)
    plt.barh(sorted_features, sorted_shap_values_high, left=sorted_shap_values_low + sorted_shap_values_medium, color='red', label='High', alpha=0.7)

    plt.xlabel('Total SHAP Value')
    plt.ylabel('Feature')
    plt.title(f'Total SHAP Values for Features - {model_name} (Stacked by Category)')
    plt.legend()
    plt.tight_layout()

    # 保存图像
    save_dir = "results"
    os.makedirs(save_dir, exist_ok=True)
    # Use the previously defined function
    png_path = os.path.join(save_dir, f"{model_name}.png")
    tiff_path = os.path.join(save_dir, f"{model_name}.tiff")
    plt.savefig(png_path, dpi=1200, bbox_inches='tight')
    plt.savefig(tiff_path, dpi=1200, bbox_inches='tight')
    plt.show()

# 定义模型和超参数
models = [
    ("RandomForest", RandomForestClassifier(n_estimators=199, max_depth=3, min_samples_split=5, max_features=1)),
    ("HistGradientBoosting", HistGradientBoostingClassifier(max_depth=9, learning_rate=0.7870616087100782, max_iter=627, min_samples_leaf=9)),
    ("XGBoost", XGBClassifier(n_estimators=151, max_depth=16, subsample=0.5261508276318083, learning_rate=0.6785879217399742, gamma=0.28628396112515064)),
    ("CatBoost", CatBoostClassifier(iterations=15, depth=10, learning_rate=0.8614076757222228, rsm=0.6773508288522174, verbose=0))
]

# 对每个模型依次训练并计算 SHAP 值
for model_name, model in models:
    print(f"\nTraining {model_name}...")
    
    # 训练模型
    model.fit(X_train, y_train)
    
    # 计算并绘制 SHAP 值
    plot_shap_values(model, X_test, model_name)
