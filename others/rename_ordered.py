import os
import re

def renumber_rgb_depth(root_dir, start_idx=0):
    """
    将 root_dir 下的 RGB/ 和 DEPTH/ 文件夹中匹配的帧重新编号为连续顺序。
    文件格式：
        RGB: <num>.npy
        DEPTH: <num>_depth.npy

    参数:
        start_idx (int): 重新编号的起点编号，例如传入 1000 则从 1000 开始编号。
    """
    rgb_dir = os.path.join(root_dir, "RGB")
    depth_dir = os.path.join(root_dir, "DEPTH")

    if not (os.path.exists(rgb_dir) and os.path.exists(depth_dir)):
        print("❌ 未找到 RGB 或 DEPTH 文件夹。")
        return

    rgb_pattern = re.compile(r"^(\d+)\.npy$")
    depth_pattern = re.compile(r"^(\d+)_depth\.npy$")

    rgb_files = {}
    depth_files = {}

    # 读取 RGB 文件
    for f in os.listdir(rgb_dir):
        m = rgb_pattern.match(f)
        if m:
            rgb_files[int(m.group(1))] = f

    # 读取 Depth 文件
    for f in os.listdir(depth_dir):
        m = depth_pattern.match(f)
        if m:
            depth_files[int(m.group(1))] = f

    # 找出共有的编号
    common_indices = sorted(set(rgb_files.keys()) & set(depth_files.keys()))

    if not common_indices:
        print("⚠️ 没有找到匹配的 RGB 和 DEPTH 文件。")
        return

    print(f"检测到 {len(common_indices)} 对匹配的文件。")

    # 按指定起点重命名
    for offset, old_idx in enumerate(common_indices):
        new_idx = start_idx + offset

        old_rgb = os.path.join(rgb_dir, rgb_files[old_idx])
        old_depth = os.path.join(depth_dir, depth_files[old_idx])

        new_rgb = os.path.join(rgb_dir, f"{new_idx:05d}.npy")
        new_depth = os.path.join(depth_dir, f"{new_idx:05d}_depth.npy")

        os.rename(old_rgb, new_rgb)
        os.rename(old_depth, new_depth)

        print(f"✅ {rgb_files[old_idx]} → {new_idx:05d}.npy, "
              f"{depth_files[old_idx]} → {new_idx:05d}_depth.npy")

    print("全部重命名完成 ✅")


if __name__ == "__main__":
    rst_path = r"/data/WangJH/dataset/final_dataset/eval/C"

    renumber_rgb_depth(rst_path, start_idx=362)
