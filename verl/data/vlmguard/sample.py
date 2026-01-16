import pandas as pd

# 输入文件路径（替换为你的实际文件路径）
input_file = '/mnt/scimaster/mlchen/verl/data/vlmguard/test.parquet'

# 输出文件路径（新文件）
output_file = '/mnt/scimaster/mlchen/verl/data/vlmguard-sa/test.parquet'

# 读取 Parquet 文件
df = pd.read_parquet(input_file)

# 提取前 10 个样本（行）
first_10_samples = df.head(200)

# 保存为新的 Parquet 文件
first_10_samples.to_parquet(output_file, engine='pyarrow')

print(f"已提取前 10 个样本并保存到 {output_file}")
print(f"原始数据形状: {df.shape}")
print(f"提取后数据形状: {first_10_samples.shape}")