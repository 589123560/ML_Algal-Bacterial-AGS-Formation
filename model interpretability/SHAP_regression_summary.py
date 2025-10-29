# Source: Fig3R.ipynb cell 1 (code)
import optuna
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor 
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import shap
import matplotlib.pyplot as plt

# 读取合并后的文件
combined_data = pd.read_excel(r"data3.xlsx")

# 分割特征和目标变量
X = combined_data[['MLSS', 'Total Chl', 'COD re', 'NH4+-N re', 'PS','PN','PNPS', 'EPS','SVI30']]
y = combined_data['D']

# 对特征和目标变量进行归一化处理
scaler_X = MinMaxScaler()
X_scaled = scaler_X.fit_transform(X)

scaler_y = MinMaxScaler()
y_scaled = scaler_y.fit_transform(y.values.reshape(-1, 1))

# 分割训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42)

# 使用最优参数
best_params = {
    "Random Forest": {'n_estimators': 127, 'max_depth': 15, 'min_samples_split': 2, 'max_features': 5},
    "HGBDT": {'max_depth': 3, 'learning_rate': 0.16653523784132637, 'max_iter': 149, 'min_samples_leaf': 2},
    "XGBoost": {'n_estimators': 473, 'max_depth': 9, 'subsample': 0.8458788804461835, 'learning_rate': 0.010007690896964835, 'gamma': 1.0208721686340457e-05},
    "CatBoost": {'iterations': 113, 'depth': 4, 'learning_rate': 0.3591285743584978, 'subsample': 0.577084601069286, 'rsm': 0.9998181621988022}
}

best_models = {
    "Random Forest": RandomForestRegressor(**best_params["Random Forest"], random_state=42),
    "HGBDT": HistGradientBoostingRegressor(**best_params["HGBDT"], random_state=42),
    "XGBoost": XGBRegressor(**best_params["XGBoost"], random_state=42),
    "CatBoost": CatBoostRegressor(**best_params["CatBoost"], random_state=42, verbose=0)
}

import os
plt.rcParams['font.family'] = 'Times New Roman'
# Create a directory to save plots if it doesn't exist
save_folder = r"C:\Users\honor\Desktop\化学\补充5\tu\reg_youhua"
os.makedirs(save_folder, exist_ok=True)

# 遍历每个最佳模型并输出结果
for name, model in best_models.items():
    print(f"\nModel: {name}")
    model.fit(X_train, y_train.ravel())

    # 模型评估
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_mse = mean_squared_error(y_train, y_train_pred)
    test_mse = mean_squared_error(y_test, y_test_pred)

    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)

    train_rmse = np.sqrt(train_mse)
    test_rmse = np.sqrt(test_mse)

    train_mae = np.mean(np.abs(y_train - y_train_pred))
    test_mae = np.mean(np.abs(y_test - y_test_pred))

    # 确保 y_test 和 y_test_pred 都是 1D 数组
    y_test = y_test.flatten()  # 转换为 1D 数组
    y_test_pred = y_test_pred.flatten()  # 转换为 1D 数组

    # 设置一个阈值，排除目标值为零或接近零的样本
    epsilon = 0.1  # 加一个小常数来避免除零错误
    mask = y_test > epsilon  # 只计算目标值大于 epsilon 的样本

    # 计算 MAPE（只考虑非零的样本）
    test_mape = np.mean(np.abs((y_test[mask] - y_test_pred[mask]) / (y_test[mask]))) * 100

    # 如果计算的 MAPE 值非常大（例如，超过 100%），你可以考虑使用 np.clip 限制它
    test_mape = np.clip(test_mape, 0, 300)  # 限制 MAPE 的最大值为 100%

    # 输出评估结果
    print(f"Train R²: {train_r2:.3f}")
    print(f"Test R²: {test_r2:.3f}")
    print(f"Train RMSE: {train_rmse:.2f}")
    print(f"Test RMSE: {test_rmse:.2f}")
    print(f"Test MAE: {test_mae:.2f}")
    print(f"Test MAPE: {test_mape:.2f}%")

    # 反归一化预测结果
    y_train_actual = scaler_y.inverse_transform(y_train.reshape(-1, 1))
    y_train_pred_actual = scaler_y.inverse_transform(y_train_pred.reshape(-1, 1))

    y_test_actual = scaler_y.inverse_transform(y_test.reshape(-1, 1))
    y_test_pred_actual = scaler_y.inverse_transform(y_test_pred.reshape(-1, 1))

    # 实际值与预测值的散点图
    plt.figure(figsize=(10, 6))
    plt.scatter(y_train_actual, y_train_pred_actual, color="gold", alpha=0.6, label="Train", edgecolors='k', marker="v")
    plt.xlim(-10, 1500)
    plt.ylim(-10, 1500)
    plt.scatter(y_test_actual, y_test_pred_actual, color="deepskyblue", alpha=0.6, label="Test", edgecolors='k', marker="o")

    # 绘制 y=x 的参考线，延长参考线范围
    x = np.linspace(-10, 1500, 1500)
    plt.plot(x, x, color='blue', linestyle='--', linewidth=1, label="y=x")

    # 图表细节
    plt.xlabel("Actual D value")
    plt.ylabel("Predicted D value")
    plt.title(f"{name} update - Actual vs Predicted D value")
    plt.legend()
    plt.grid(True)
    plt.text(1250, 100, f"Train R²: {train_r2:.3f}\nTest R²: {test_r2:.3f}\nTrain RMSE: {train_rmse:.2f}\nTest RMSE: {test_rmse:.2f}", fontsize=10, bbox=dict(facecolor='white', alpha=0.7))
    
    # Save the scatter plot as a PNG file
    scatter_plot_path = os.path.join(save_folder, f"{name} update_actual_vs_predicted.png")
    plt.savefig(scatter_plot_path)
    plt.close()

    # SHAP总结图
    explainer = shap.Explainer(model, X_train)
    shap_values = explainer(X_train)
    feature_names = X.columns.tolist()

    plt.figure(figsize=(10, 6))
    plt.xlim(-0.05, 0.15)
    shap.summary_plot(shap_values, X_train, plot_type="dot", feature_names=feature_names, show=False)

    # Save the SHAP summary plot as a PNG file
    shap_summary_plot_path = os.path.join(save_folder, f"{name} update_shap_summary_plot.png")
    
    save_dir = "results"
    os.makedirs(save_dir, exist_ok=True)
    # Use the previously defined function
    png_path = os.path.join(save_dir, f"{name}.png")
    tiff_path = os.path.join(save_dir, f"{name}.tiff")
    plt.savefig(png_path, dpi=1200, bbox_inches='tight')
    plt.savefig(tiff_path, dpi=1200, bbox_inches='tight')
    plt.show()
