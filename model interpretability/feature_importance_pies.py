# Source: Fig4F.ipynb cell 2 (code)
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from catboost import CatBoostClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
plt.rcParams['font.family'] = 'Times New Roman'

# 分离特征 (X) 和目标变量 (y)
X = df.drop(columns=['D_encoded'])  # 特征列
y = df['D_encoded']  # 目标变量 D_encoded

# 特征和目标变量归一化
scaler_X = MinMaxScaler()
X_scaled = scaler_X.fit_transform(X)

# 拆分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Random Forest
rf_params = {'n_estimators': 144, 'max_depth': 10, 'min_samples_split': 8, 'max_features': 6}
model_rf = RandomForestClassifier(**rf_params)
model_rf.fit(X_train, y_train)

# XGBoost
xgb_params = {'n_estimators': 393, 'max_depth': 15, 'subsample': 0.700569810302583, 'learning_rate': 0.9074549565597728, 'gamma': 0.2673715853470364}
model_xgb = xgb.XGBClassifier(**xgb_params)
model_xgb.fit(X_train, y_train)

# CatBoost
catboost_params = {
    'iterations': 125, 'depth': 4, 'learning_rate': 0.1920177491881227, 'subsample': 0.5084831434866031, 'rsm': 0.7186002128595137,
    'bootstrap_type': 'Bernoulli'  # Ensure compatibility with 'subsample'
}
model_catboost = CatBoostClassifier(**catboost_params)
model_catboost.fit(X_train, y_train)

# HistGradientBoosting
hgbdt_params = {
    'max_depth': 9, 'learning_rate': 0.7870616087100782, 'max_iter': 627, 'min_samples_leaf': 9
}
model_hgbdt = HistGradientBoostingClassifier(**hgbdt_params)
model_hgbdt.fit(X_train, y_train)

# Function to plot pie chart based on feature importance
def plot_feature_importance_pie(model, X_columns, model_name):
    # Get feature importance based on the model type
    if isinstance(model, RandomForestClassifier):
        feature_importance = model.feature_importances_
    elif isinstance(model, xgb.XGBClassifier):
        feature_importance = model.feature_importances_
    elif isinstance(model, CatBoostClassifier):
        feature_importance = model.get_feature_importance()
    elif isinstance(model, HistGradientBoostingClassifier):
        feature_importance = model.feature_importances_  # Corrected for HGBDT

    # Create DataFrame for plotting
    importance_df = pd.DataFrame({
        'Feature': X_columns,
        'Importance': feature_importance
    })

    # Plot pie chart
    labels = importance_df['Feature']
    sizes = importance_df['Importance']
    colors = plt.cm.Paired(range(len(labels)))  # Use different colors for each feature

    plt.figure(figsize=(6, 6))
    plt.pie(sizes, labels=labels, colors=colors, autopct='%1.2f%%', startangle=140)

    # Set equal aspect ratio to ensure pie chart is drawn as a circle
    plt.axis('equal')#
    plt.title(f'Feature Importance - {model_name}')
    # 保存图像
    save_dir = "results"
    os.makedirs(save_dir, exist_ok=True)
    # Use the previously defined function
    png_path = os.path.join(save_dir, f"{model_name}.png")
    tiff_path = os.path.join(save_dir, f"{model_name}.tiff")
    plt.savefig(png_path, dpi=1200, bbox_inches='tight')
    plt.savefig(tiff_path, dpi=1200, bbox_inches='tight')
    plt.show()

# Plot pie charts for each model
plot_feature_importance_pie(model_rf, X.columns, "RandomForest")
plot_feature_importance_pie(model_xgb, X.columns, "XGBoost")
plot_feature_importance_pie(model_catboost, X.columns, "CatBoost")
#plot_feature_importance_pie(model_hgbdt, X.columns, "HGBDT")
