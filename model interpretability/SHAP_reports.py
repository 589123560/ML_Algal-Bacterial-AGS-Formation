# Source: FigS10.ipynb cell 1 (code)
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import xgboost as xgb
from catboost import CatBoostClassifier
import shap
import matplotlib.pyplot as plt
import os

# 设置全局字体为 Times New Roman
plt.rcParams['font.family'] = 'Times New Roman'
# 确保中文显示正常（如果特征名有中文）
plt.rcParams['axes.unicode_minus'] = False

# 加载数据
file_path = r'data3_with_encoded_labels.xlsx'
df = pd.read_excel(file_path)
X = df.drop(columns=['D_encoded'])
y = df['D_encoded']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 定义4个模型
models = [
    ("RandomForest", RandomForestClassifier(n_estimators=199, max_depth=3, min_samples_split=5, max_features=1)),
    ("HistGradientBoosting", HistGradientBoostingClassifier(max_depth=9, learning_rate=0.7870616087100782, max_iter=627, min_samples_leaf=9)),
    ("XGBoost", xgb.XGBClassifier(n_estimators=151, max_depth=16, subsample=0.5261508276318083, learning_rate=0.6785879217399742, gamma=0.28628396112515064)),
    ("CatBoost", CatBoostClassifier(iterations=15, depth=10, learning_rate=0.8614076757222228, rsm=0.6773508288522174, verbose=0))
]

save_dir = "results"
os.makedirs(save_dir, exist_ok=True)

for model_name, model in models:
    print(f"\n===== {model_name} =====")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))
    
    # 生成SHAP值
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    
    # 为每个类别绘制并保存SHAP图（关键修改）
    for class_idx in [0, 1, 2]:
        # 显式创建新画布
        plt.figure(figsize=(10, 6))  # 固定画布大小
        # 绘制SHAP图时指定show=False，避免自动显示导致的上下文丢失
        shap.summary_plot(
            shap_values[:, :, class_idx],
            X_test,
            feature_names=X_test.columns,
            title=f"{model_name} - Class {class_idx}",
            show=False  # 不自动显示，由matplotlib控制
        )
        # 调整布局
        plt.tight_layout()
        # 保存图片
        png_path = os.path.join(save_dir, f"{model_name}_class_{class_idx}.png")
        tiff_path = os.path.join(save_dir, f"{model_name}_class_{class_idx}.tiff")
        plt.savefig(png_path, dpi=1200, bbox_inches='tight')
        plt.savefig(tiff_path, dpi=1200, bbox_inches='tight')
        # 显示图片并关闭画布（避免内存泄漏和图像叠加）
        plt.show()
        plt.close()  # 强制关闭当前画布

print(f"所有图片已保存至 {save_dir} 目录")
