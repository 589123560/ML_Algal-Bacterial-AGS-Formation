# Source: Fig3R.ipynb cell 3 (code)
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
import os

# 设置全局字体为 Times New Roman
plt.rcParams['font.family'] = 'Times New Roman'

# Load the combined dataset
combined_data = pd.read_excel(r"data3.xlsx")

# Split features and target variable
X1 = combined_data[['MLSS', 'Total Chl', 'COD re', 'NH4+-N re', 'PS', 'PN', 'PNPS', 'EPS', 'SVI30']]
y1 = combined_data['D']

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X1, y1, test_size=0.2, random_state=42)

# Define models with optimized parameters
models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=127, max_depth=15, min_samples_split=2, max_features=5
    ),
    "HGBDT": HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.16653523784132637, max_iter=149, min_samples_leaf=2
    ),
    "XGBoost": XGBRegressor(
        n_estimators=473, max_depth=9, subsample=0.8458788804461835,
        learning_rate=0.010007690896964835, gamma=1.0208721686340457e-05
    ),
    "CatBoost": CatBoostRegressor(
        iterations=113, depth=4, learning_rate=0.3591285743584978,
        subsample=0.577084601069286, rsm=0.9998181621988022, verbose=0
    )
}

# Color palette for models
model_colors = {
    "Random Forest": "dodgerblue",
    "HGBDT": "darkorange",
    "XGBoost": "forestgreen",
    "CatBoost": "mediumvioletred"
}

# Train models and plot each separately
for model_name, model in models.items():
    print(f"Training {model_name}...")
    model.fit(X_train, y_train)

    # 使用原始测试集进行预测
    y_pred_full = model.predict(X_test)

    # 找出异常值，比如大于均值的 3 倍标准差
    threshold = y_test.mean() + 3 * y_test.std()
    mask = y_test < threshold  # 只保留小于阈值的点

    # 应用过滤（注意不要修改原始 y_test）
    X_test_filtered = X_test[mask]
    y_test_filtered = y_test[mask]
    y_pred_filtered = model.predict(X_test_filtered)

    # Plot observed vs predicted
    plt.figure(figsize=(12, 8))
    plt.plot(y_test_filtered.values, label='Observed', marker='o', linestyle='None',
             markersize=8, alpha=0.6, color='gray')
    plt.plot(y_pred_filtered, label=f'Predicted ({model_name})',
             linestyle='-', linewidth=3, alpha=0.8, color=model_colors[model_name])
    plt.xlabel("Testing sample", fontsize=14)
    plt.ylabel("Diameter(μm)", fontsize=14)
    plt.title(f"Observed vs Predicted for {model_name}", fontsize=16)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.gca().set_facecolor('whitesmoke')
    plt.tight_layout()

    save_dir = "results"
    os.makedirs(save_dir, exist_ok=True)
    png_path = os.path.join(save_dir, f"{model_name}.png")
    tiff_path = os.path.join(save_dir, f"{model_name}.tiff")
    plt.savefig(png_path, dpi=1200, bbox_inches='tight')
    plt.savefig(tiff_path, dpi=1200, bbox_inches='tight')
    plt.show()
