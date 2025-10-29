# Source: TableS5.ipynb cell 1 (code)
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
from itertools import combinations
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.ensemble import GradientBoostingRegressor
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor 
import numpy as np

# 数据准备
combined_data = pd.read_excel('data3.xlsx')
X = combined_data[['MLSS', 'Total Chl', 'COD re', 'NH4+-N re', 'PS','PN','PNPS', 'EPS', 'SVI30']]
y = combined_data['D']  # 使用原始的 'D' 作为回归目标变量

# 特征归一化
scaler_X = MinMaxScaler()
X_scaled = scaler_X.fit_transform(X)

# 拆分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# 特征列表
#feature_names = X.columns

# 存储结果
results = []

# 遍历从1个特征到7个特征的所有组合
for n_features in range(1, len(feature_names) + 1):
    # 获取所有特征的组合
    for selected_features in combinations(range(len(feature_names)), n_features):
        selected_feature_names = [feature_names[i] for i in selected_features]
        eliminated_features = list(set(feature_names) - set(selected_feature_names))
        
        # ------------------ Random Forest ------------------
        print("Training Random Forest...")
        model_rf = RandomForestRegressor()
        model_rf.fit(X_train[:, selected_features], y_train)
        
        # 预测并计算评估指标
        y_pred_train = model_rf.predict(X_train[:, selected_features])
        y_pred_test = model_rf.predict(X_test[:, selected_features])
        
        rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
        rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
        r2_train = r2_score(y_train, y_pred_train)
        r2_test = r2_score(y_test, y_pred_test)
        
        # ------------------ HGBDT ------------------
        print("Training HGBDT...")
        model_gbdt = HistGradientBoostingRegressor()
        model_gbdt.fit(X_train[:, selected_features], y_train)
        
        y_pred_train_gbdt = model_gbdt.predict(X_train[:, selected_features])
        y_pred_test_gbdt = model_gbdt.predict(X_test[:, selected_features])
        
        rmse_train_gbdt = np.sqrt(mean_squared_error(y_train, y_pred_train_gbdt))
        rmse_test_gbdt = np.sqrt(mean_squared_error(y_test, y_pred_test_gbdt))
        r2_train_gbdt = r2_score(y_train, y_pred_train_gbdt)
        r2_test_gbdt = r2_score(y_test, y_pred_test_gbdt)
        
        # ------------------ XGBoost ------------------
        print("Training XGBoost...")
        model_xgb = xgb.XGBRegressor()
        model_xgb.fit(X_train[:, selected_features], y_train)
        
        y_pred_train_xgb = model_xgb.predict(X_train[:, selected_features])
        y_pred_test_xgb = model_xgb.predict(X_test[:, selected_features])
        
        rmse_train_xgb = np.sqrt(mean_squared_error(y_train, y_pred_train_xgb))
        rmse_test_xgb = np.sqrt(mean_squared_error(y_test, y_pred_test_xgb))
        r2_train_xgb = r2_score(y_train, y_pred_train_xgb)
        r2_test_xgb = r2_score(y_test, y_pred_test_xgb)
        
        # ------------------ CatBoost ------------------
        print("Training CatBoost...")
        model_catboost = CatBoostRegressor(iterations=500, learning_rate=0.1, depth=6, verbose=0)
        model_catboost.fit(X_train[:, selected_features], y_train)
        
        y_pred_train_catboost = model_catboost.predict(X_train[:, selected_features])
        y_pred_test_catboost = model_catboost.predict(X_test[:, selected_features])
        
        rmse_train_catboost = np.sqrt(mean_squared_error(y_train, y_pred_train_catboost))
        rmse_test_catboost = np.sqrt(mean_squared_error(y_test, y_pred_test_catboost))
        r2_train_catboost = r2_score(y_train, y_pred_train_catboost)
        r2_test_catboost = r2_score(y_test, y_pred_test_catboost)

        # 记录结果
        results.append([
            f'#{len(results)+1}', 
            ', '.join(eliminated_features), 
            rmse_train, rmse_test, r2_train, r2_test,
            rmse_train_gbdt, rmse_test_gbdt, r2_train_gbdt, r2_test_gbdt,
            rmse_train_xgb, rmse_test_xgb, r2_train_xgb, r2_test_xgb,
            rmse_train_catboost, rmse_test_catboost, r2_train_catboost, r2_test_catboost
        ])

# 将结果转换为 DataFrame
results_df = pd.DataFrame(results, columns=[
    'Candidates', 'Eliminated features', 
    'RF_RMSE_train', 'RF_RMSE_test', 'RF_R2_train', 'RF_R2_test',
    'GBDT_RMSE_train', 'GBDT_RMSE_test', 'GBDT_R2_train', 'GBDT_R2_test',
    'XGBoost_RMSE_train', 'XGBoost_RMSE_test', 'XGBoost_R2_train', 'XGBoost_R2_test',
    'CatBoost_RMSE_train', 'CatBoost_RMSE_test', 'CatBoost_R2_train', 'CatBoost_R2_test'
])

# 保存到 CSV 文件
results_df.to_csv('feature_difference.csv', index=False)
