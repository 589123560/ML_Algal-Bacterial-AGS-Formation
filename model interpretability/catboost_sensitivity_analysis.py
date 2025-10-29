# Source: TableS10.ipynb cell 1 (code)
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
# 设置全局字体为 Times New Roman
plt.rcParams['font.family'] = 'Times New Roman'

# ======================
# 基础配置（可按需修改）
# ======================
data_path   = r"data3.xlsx"   # 训练/归一化所用数据
model_path  = r"model_regression\CatBoost_model.pkl"  # 已训练好的模型

# 扫描配置
range_ratio = 0.50     # 围绕原始值的比例范围；0.50 表示 -50% 到 +50%
num_points  = 1000    # 每个特征在范围内的采样点数（越大越平滑）
save_csv    = True
csv_path    = "sweep_pm50_CatBoost.csv"

# ======================
# 读取数据并训练归一化器
# ======================
combined_data = pd.read_excel(data_path)

# 特征列与目标列
columns = ['MLSS', 'Total Chl', 'COD re', 'NH4+-N re', 'PS', 'PN', 'PNPS', 'EPS', 'SVI30']
target_col = 'D'

X = combined_data[columns]
y = combined_data[target_col]

# 归一化器（用训练数据 fit）
scaler_X = MinMaxScaler()
X_scaled = scaler_X.fit_transform(X)

scaler_y = MinMaxScaler()
y_scaled = scaler_y.fit_transform(y.values.reshape(-1, 1))

# ======================
# 加载模型
# ======================
model = joblib.load(model_path)

# ======================
# 测试样本（9个特征）
# ======================
test_data = np.array([
    1978.614026, 0.821865379, 90.78498294, 100.1408691, 21.32633929,
    44.55044643, 2.088987042, 65.87678571, 60
], dtype=float)

# 校验顺序
assert len(test_data) == len(columns), "test_data 长度应与 columns 一致。"

# ======================
# 原始点的预测（用于参考）
# ======================
test_data_scaled = scaler_X.transform(test_data.reshape(1, -1))
original_scaled_pred = model.predict(test_data_scaled)
original_pred_value = scaler_y.inverse_transform(original_scaled_pred.reshape(-1, 1))[0, 0]
print(f"原始数据的归一化预测值（D）：{float(original_scaled_pred[0])}")
print(f"逆变换后的预测值（D）：{original_pred_value}")

# ======================
# 扫参：对每个特征在“原始值 ± range_ratio”范围内等距采样
# ======================
feature_values = {feat: [] for feat in columns}   # 横轴：特征真实值
feature_impacts = {feat: [] for feat in columns}  # 纵轴：Predicted D
relative_changes = {feat: [] for feat in columns} # 辅助：相对变化百分比

records = []  # 用于保存 CSV 的长表数据

for i, feature in enumerate(columns):
    orig_x = float(test_data[i])

    # 若原始值为 0，则给一个对称的小范围（防止全为 0）
    if orig_x == 0.0:
        # 以训练数据均值的百分比做范围，也可以自定义
        base = float(X[feature].mean())
        vmin = -range_ratio * base
        vmax = +range_ratio * base
    else:
        vmin = orig_x * (1 - range_ratio)
        vmax = orig_x * (1 + range_ratio)

    sweep_vals = np.linspace(vmin, vmax, num_points)

    preds = []
    rels  = []  # (v - orig_x)/orig_x

    for v in sweep_vals:
        modified = test_data.copy()
        modified[i] = v
        modified_df = pd.DataFrame([modified], columns=columns)
        x_scaled = scaler_X.transform(modified_df)
        y_scaled_hat = model.predict(x_scaled)
        y_hat = scaler_y.inverse_transform(y_scaled_hat.reshape(-1, 1))[0, 0]

        preds.append(y_hat)
        # 相对变化（%）
        if orig_x != 0:
            rels.append((v - orig_x) / orig_x * 100.0)
        else:
            rels.append(np.nan)

        # 记录到长表
        records.append({
            "Feature": feature,
            "OriginalValue": orig_x,
            "FeatureValue": v,
            "DeltaPct": rels[-1],      # 相对原始值的变化百分比
            "PredictedD": y_hat
        })

    feature_values[feature]  = sweep_vals.tolist()
    feature_impacts[feature] = preds
    relative_changes[feature]= rels

# 保存 CSV
if save_csv:
    df_out = pd.DataFrame(records)
    df_out.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"扫参结果已保存：{csv_path}")

# ======================
# 可视化 1：横轴为“特征真实值”，并标出原始值
# ======================
rows, cols = 3, 3
plt.figure(figsize=(14, 10))
# 调整子图间距（hspace控制上下间距，wspace控制左右间距）
plt.subplots_adjust(hspace=0.4, wspace=0.3)  

for idx, feature in enumerate(columns, start=1):
    plt.subplot(rows, cols, idx)
    plt.plot(feature_values[feature], feature_impacts[feature], label=feature)
    orig_x = test_data[columns.index(feature)]
    plt.axvline(x=orig_x, linestyle='--', linewidth=1, label='Original')
    plt.title(f"Impact of {feature} on D (±{int(range_ratio*100)}%)", fontsize=10)
    plt.xlabel(f"{feature} (real value)", fontsize=8)
    plt.ylabel("Predicted D", fontsize=8)
    plt.grid(True, ls=':')
    plt.legend(fontsize=7, loc='best')

# 先调整布局再保存
plt.tight_layout()  
save_dir = "results"
os.makedirs(save_dir, exist_ok=True)
png_path = os.path.join(save_dir, f"CatBoost_TableS10.png")
tiff_path = os.path.join(save_dir, f"CatBoost_TableS10.tiff")
plt.savefig(png_path, dpi=1200, bbox_inches='tight')
plt.savefig(tiff_path, dpi=1200, bbox_inches='tight')
plt.show()

# ======================
# 可视化 2（可选）：横轴为相对变化百分比
# ======================
plt.figure(figsize=(14, 10))
plt.subplots_adjust(hspace=0.4, wspace=0.3)  # 同样调整间距

for idx, feature in enumerate(columns, start=1):
    plt.subplot(rows, cols, idx)
    plt.plot(relative_changes[feature], feature_impacts[feature], label=feature)
    plt.axvline(x=0.0, linestyle='--', linewidth=1, label='0% (Original)')
    plt.title(f"Sensitivity of {feature} (Δ% vs D)", fontsize=10)
    plt.xlabel(f"Δ{feature} (%) relative to original", fontsize=8)
    plt.ylabel("Predicted D", fontsize=8)
    plt.grid(True, ls=':')
    plt.legend(fontsize=7, loc='best')

plt.tight_layout()  # 先布局再保存
png_path = os.path.join(save_dir, f"CatBoost_TableS10_sensitivity.png")  # 避免覆盖
tiff_path = os.path.join(save_dir, f"CatBoost_TableS10_sensitivity.tiff")
plt.savefig(png_path, dpi=1200, bbox_inches='tight')
plt.savefig(tiff_path, dpi=1200, bbox_inches='tight')
plt.show()
