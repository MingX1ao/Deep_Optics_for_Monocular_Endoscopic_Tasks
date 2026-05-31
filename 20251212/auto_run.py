import subprocess
import sys
from pathlib import Path

# ================= 配置区域 =================

# 定义要搜索的超参数列表 (单位: 米)
# 例如: 1.3e-3 代表 1.3mm
sensor_distances = [1.1e-3, 1.3e-3, 1.5e-3] 
plate_distances = [1.9e-3, 2.0e-3]

# ===========================================

def main():
    # 获取 train.py 的路径 (假设在同一目录下)
    current_dir = Path(__file__).parent
    train_script = current_dir / "train.py"

    if not train_script.exists():
        print(f"Error: train.py not found at {train_script}")
        return

    print(f"Found train script at: {train_script}")
    total_experiments = len(sensor_distances) * len(plate_distances)
    count = 0

    for sd in sensor_distances:
        for pd in plate_distances:
            count += 1
            print(f"\n{'='*60}")
            print(f"Experiment {count}/{total_experiments}")
            print(f"Running training with:")
            print(f"  SENSOR_DISTANCE     = {sd} ({sd*1e3:.1f} mm)")
            print(f"  DISTANCE_PLATE_LENS = {pd} ({pd*1e3:.1f} mm)")
            print(f"{'='*60}\n")
            
            # 构建命令行参数
            cmd = [
                sys.executable, str(train_script),
                "--sensor_dist", str(sd),
                "--plate_dist", str(pd)
            ]
            
            try:
                # 运行训练脚本
                subprocess.run(cmd, check=True)
            except subprocess.CalledProcessError as e:
                print(f"!!! Training failed for configuration {sd}, {pd}")
                print(f"Error: {e}")
                continue
            except KeyboardInterrupt:
                print("\nInterrupted by user.")
                return

    print("\nAll experiments completed.")

if __name__ == "__main__":
    main()