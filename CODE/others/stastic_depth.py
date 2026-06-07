# %%
import os
import numpy as np
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor
import glob

def process_batch(file_paths, bins, bin_range):
    """
    单个进程处理一批文件：计算局部直方图和统计量
    """
    # 局部统计量初始化
    local_hist = np.zeros(bins, dtype=np.int64)
    local_sum = 0.0
    local_sum_sq = 0.0
    local_count = 0
    local_min = float('inf')
    local_max = float('-inf')

    for file_path in file_paths:
        try:
            # 加载数据 (float32计算更快且防止溢出)
            data = np.load(file_path).astype(np.float32)
            
            # 筛选逻辑 (和你的一致)
            valid_mask = (data > 0.0) & (data < 0.2)
            valid_data = data[valid_mask]

            if valid_data.size == 0:
                continue

            # 1. 累积统计量 (用于计算均值、方差)
            local_count += valid_data.size
            local_sum += np.sum(valid_data)
            local_sum_sq += np.sum(valid_data ** 2)
            local_min = min(local_min, np.min(valid_data))
            local_max = max(local_max, np.max(valid_data))

            # 2. 累积直方图 (直接统计落入每个区间的数据量)
            # 使用 np.histogram 计算频数
            hist, _ = np.histogram(valid_data, bins=bins, range=bin_range)
            local_hist += hist
            
        except Exception as e:
            print(f"Error processing {file_path}: {e}")

    return local_hist, local_sum, local_sum_sq, local_count, local_min, local_max

def fast_plot_npy_statistics(folder_path, bins=100, data_range=(0.0, 0.2), max_workers=8):
    """
    主函数：多进程并行统计
    """
    # 获取所有文件路径
    file_paths = glob.glob(os.path.join(folder_path, "*.npy"))
    total_files = len(file_paths)
    
    if total_files == 0:
        print("该文件夹下没有 .npy 文件")
        return

    print(f"发现 {total_files} 个文件，开始使用 {max_workers} 个进程并行处理...")

    # 将文件列表切分为多个 chunk 分给不同进程
    chunk_size = total_files // max_workers + 1
    chunks = [file_paths[i:i + chunk_size] for i in range(0, total_files, chunk_size)]

    # 全局统计量初始化
    global_hist = np.zeros(bins, dtype=np.int64)
    global_sum = 0.0
    global_sum_sq = 0.0
    global_count = 0
    global_min = float('inf')
    global_max = float('-inf')

    # 开启进程池
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # 提交任务
        futures = [executor.submit(process_batch, chunk, bins, data_range) for chunk in chunks]
        
        # 收集结果
        for future in futures:
            l_hist, l_sum, l_sum_sq, l_count, l_min, l_max = future.result()
            
            global_hist += l_hist
            global_sum += l_sum
            global_sum_sq += l_sum_sq
            global_count += l_count
            global_min = min(global_min, l_min)
            global_max = max(global_max, l_max)

    if global_count == 0:
        print("没有有效数据（可能所有数据都被过滤了）")
        return

    # 计算最终统计量
    mean = global_sum / global_count
    # 方差公式: E[X^2] - (E[X])^2
    variance = (global_sum_sq / global_count) - (mean ** 2)
    std_dev = np.sqrt(variance)

    print("-" * 30)
    print(f"处理完成！有效像素总数：{global_count}")
    print(f"最小值：{global_min}")
    print(f"最大值：{global_max}")
    print(f"均值：{mean:.6f}")
    print(f"标准差：{std_dev:.6f}")
    print("-" * 30)

    # 画图
    # 生成 bin 的边缘
    bin_edges = np.linspace(data_range[0], data_range[1], bins + 1)
    # 取 bin 的中心点用于画 bar 图
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    # 柱子的宽度
    width = (data_range[1] - data_range[0]) / bins

    plt.figure(figsize=(10, 6))
    plt.bar(bin_centers, global_hist, width=width, color='skyblue', edgecolor='black', alpha=0.8)
    
    # 标注统计信息
    info_text = (f"Count: {global_count}\n"
                 f"Mean: {mean:.4f}\n"
                 f"Std: {std_dev:.4f}")
    # plt.text(0.95, 0.95, info_text, transform=plt.gca().transAxes, 
    #          verticalalignment='top', horizontalalignment='right', 
    #          bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))

    plt.title('Data Distribution (Colonoscopy)', fontdict={'fontsize': 24})
    plt.xlabel('Depth Value / m', fontsize=24)
    plt.ylabel('Frequency', fontsize=24)
    plt.tick_params(labelsize=24)
    # plt.grid(False, linestyle='--', alpha=0.3)
    plt.show()

if __name__ == '__main__':
    folder = r"/data/WangJH/dataset/final_dataset/train/changwei/DEPTH"
    
    # 这里的 data_range 对应你代码里的 data < 0.2 和 data > 0.0
    # max_workers 建议设置为你的 CPU 核心数
    fast_plot_npy_statistics(folder, bins=100, data_range=(0.0, 0.2), max_workers=20)
# %%
