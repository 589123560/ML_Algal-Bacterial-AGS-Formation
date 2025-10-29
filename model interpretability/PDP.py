# Source: Fig3R.ipynb cell 4 (code)
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
import seaborn as sns
from sklearn.inspection import partial_dependence
from scipy.interpolate import splev, splrep
import numpy as np
import os
plt.rcParams['font.family'] = 'Times New Roman'

# Load the combined dataset
combined_data = pd.read_excel(r"data3.xlsx")

# Split features and target variable
X1 = combined_data[['MLSS', 'Total Chl', 'COD re', 'NH4+-N re', 'PS', 'PN', 'PNPS', 'EPS', 'SVI30']]
y1 = combined_data['D']

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X1, y1, test_size=0.2, random_state=42)

# Define the models to be used
features = ['MLSS', 'Total Chl', 'COD re', 'NH4+-N re', 'PS', 'PN', 'PNPS', 'EPS', 'SVI30']
# 定义模型列表
models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=127, 
        max_depth=15, 
        min_samples_split=2, 
        max_features=5
    ),
    "HGBDT": HistGradientBoostingRegressor(
        max_depth=3, 
        learning_rate=0.16653523784132637, 
        max_iter=149, 
        min_samples_leaf=2
    ),
    "XGBoost": XGBRegressor(
        n_estimators=473, 
        max_depth=9, 
        subsample=0.8458788804461835, 
        learning_rate=0.010007690896964835, 
        gamma=1.0208721686340457e-05
    ),
    "CatBoost": CatBoostRegressor(
        iterations=113, 
        depth=4, 
        learning_rate=0.3591285743584978, 
        subsample=0.577084601069286, 
        rsm=0.9998181621988022, 
        verbose=0
    )
}

# 修改部分：保存数据时包含 'y上' 和 'y下'（计算上下置信区间）
for model_name, model in models.items():
    print(f"正在训练 {model_name}...")
    model.fit(X_train, y_train)

    # 为每个特征绘制部分依赖图并保存数据
    for feature in features:
        pdp_result = partial_dependence(model, X_train, [feature], kind="both", grid_resolution=50)

        plot_x = pd.Series(pdp_result['grid_values'][0]).rename('x')
        plot_individual = pdp_result['individual']
        plot_y = pdp_result['average'][0]

        # 计算上下置信区间（假设95%置信区间）
        lower_bound = np.percentile(plot_individual[0], 55, axis=0)
        upper_bound = np.percentile(plot_individual[0], 73, axis=0)

        # 插值
        tck = splrep(plot_x, plot_y, s=5)
        xnew = np.linspace(plot_x.min(), plot_x.max(), 100)
        ynew = splev(xnew, tck, der=0)

        # 保存数据到 DataFrame
        plot_df = pd.DataFrame({
            'x': plot_x,
            'y': plot_y,
            'y_lower': lower_bound,
            'y_upper': upper_bound
        })

        # 创建一个新的图形
        plt.figure(figsize=(8, 6))
        sns.lineplot(data=plot_df, x="x", y="y", color='k', linewidth=1.5, linestyle='--', alpha=0.6)
        plt.plot(xnew, ynew, linewidth=2)
        sns.rugplot(data=combined_data.sample(20), x=feature, height=.05, color='k', alpha=0.3)

        x_min = plot_x.min() - (plot_x.max() - plot_x.min()) * 0.1
        x_max = plot_x.max() + (plot_x.max() - plot_x.min()) * 0.1
        plt.title(f'{feature} ({model_name})', fontsize=12)
        plt.ylabel('Partial Dependence')
        plt.xlabel(feature)
        plt.xlim(x_min, x_max)
        plt.gca().patch.set_facecolor("lightblue")
        plt.gca().patch.set_alpha(0.2)

        save_folder = "results"

        # 保存每个图像
        plot_filename = f"{model_name}_{feature}_partial_dependence.png"
        tiff_filename = f"{model_name}_{feature}_partial_dependence.tiff"
        plot_path = os.path.join(save_folder, plot_filename)
        tiff_path = os.path.join(save_folder, tiff_filename)

        plt.savefig(plot_path, dpi=1200, bbox_inches='tight')
        plt.savefig(tiff_path, dpi=1200, bbox_inches='tight')
        plt.close()  # 关闭当前图形，以避免多图叠加
        print(f"已保存图像: {plot_path}")
