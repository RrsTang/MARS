# 方法1：使用 pandas（推荐，适合大文件）
import pandas as pd

# 读取逗号分隔的文件
df = pd.read_csv('amazon-baby.inter', sep=',')

# 保存为制表符分隔
df.to_csv('output.inter', sep='\t', index=False)

print("转换完成")