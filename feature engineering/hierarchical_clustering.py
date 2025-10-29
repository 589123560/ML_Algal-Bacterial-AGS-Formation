# Source: Fig3R.ipynb cell 2 (code)
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from sklearn.preprocessing import StandardScaler
import os
plt.rcParams['font.family'] = 'Times New Roman'
# === 参数 ===
file_path = "data3.xlsx"
exclude_features = ["D"]      # 不参与聚类的特征
n_clusters = 3                # 想要的特征类别数，可改

# 1) 读取数据
#df = pd.read_excel(file_path, sheet_name=0)

# 2) 丢弃不参与的特征
use_cols = [c for c in df.columns if c not in exclude_features]
X = df[use_cols].copy()

# 3) 标准化（按样本维度标准化各特征）
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4) 转置 → 对“特征”做聚类
X_T = X_scaled.T   # shape: (n_features, n_samples)

# 5) 层次聚类（Ward）
Z = linkage(X_T, method="ward")

# 6) 画树状图（特征名作为标签）
plt.figure(figsize=(10, 6))
dendrogram(Z, labels=use_cols, leaf_rotation=90, leaf_font_size=10)
plt.title("Hierarchical Clustering of Features (excluding D)")
plt.xlabel("Features")
plt.ylabel("Distance")
plt.tight_layout()

save_dir = "results"
os.makedirs(save_dir, exist_ok=True)
# Use the previously defined function
png_path = os.path.join(save_dir, f"cengci.png")
tiff_path = os.path.join(save_dir, f"cengci.tiff")
plt.savefig(png_path, dpi=1200, bbox_inches='tight')
plt.savefig(tiff_path, dpi=1200, bbox_inches='tight')
plt.show()


'''
# 7) 提取聚类标签并导出
labels = fcluster(Z, t=n_clusters, criterion="maxclust")
out = pd.DataFrame({"Feature": use_cols, "Cluster": labels}).sort_values("Cluster")
out.to_csv("feature_clusters.csv", index=False, encoding="utf-8-sig")
print("聚类完成，结果已保存为 feature_clusters.csv（UTF-8-SIG，中文不乱码）。")
'''
