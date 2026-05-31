import os
import glob
import numpy as np
import pywt
from collections import deque
from tqdm import tqdm
from pathlib import Path

class StrictReflectionDetector:
    def __init__(self, bins=256):
        self.bins = bins

    def _enhance_image(self, img):
        """
        论文 3.1: Reflection Enhancement
        NewRGB = OldRGB * (1 - S)
        其中 S = 1 - min/max. 简化后 -> NewRGB = OldRGB * (min/max)
        """
        # img: [3, H, W], float, 0-255
        
        # 为了避免除以0，加一个极小值
        min_c = np.min(img, axis=0)
        max_c = np.max(img, axis=0) + 1e-6
        
        ratio = min_c / max_c
        
        # 论文中并未明确说明增强后用哪个通道做直方图
        # 但通常取增强后图像的亮度(灰度)或最大通道
        # 这里计算增强后的 RGB 图，然后取其灰度用于直方图分析
        enhanced_rgb = img * ratio
        enhanced_gray = np.mean(enhanced_rgb, axis=0)
        
        return enhanced_gray

    def _visushrink_denoising(self, hist):
        """
        论文 3.2: Histogram Denoising using Wavelets (VisuShrink)
        使用 Haar 小波和通用阈值 (Universal Threshold)
        """
        # 1. 小波分解 (Haar)
        coeffs = pywt.wavedec(hist, 'haar', level=None)
        
        # 2. 估计噪声标准差 sigma
        # Donoho & Johnstone 方法: 使用第一层细节系数(High frequency)的 MAD 估计
        detail_coeffs = coeffs[-1]
        mad = np.median(np.abs(detail_coeffs - np.median(detail_coeffs)))
        sigma = mad / 0.6745
        
        # 3. 计算通用阈值 Tv (Eq. 4)
        M = len(hist)
        threshold = sigma * np.sqrt(2 * np.log(M))
        
        # 4. 软阈值处理 (Soft Thresholding)
        denoised_coeffs = []
        # 近似系数(第一个)通常不处理或少处理，但VisuShrink通常对所有细节系数处理
        denoised_coeffs.append(coeffs[0]) 
        for i in range(1, len(coeffs)):
            denoised_coeffs.append(pywt.threshold(coeffs[i], threshold, mode='soft'))
            
        # 5. 小波重构
        denoised_hist = pywt.waverec(denoised_coeffs, 'haar')
        
        # 修正长度可能因padding导致的不一致
        if len(denoised_hist) > len(hist):
            denoised_hist = denoised_hist[:len(hist)]
            
        return denoised_hist

    def _find_spike_threshold(self, hist):
        """
        论文 3.3: Specular bump thresholding
        寻找直方图最右侧 Bump 的起始点 (导数为正的最后一段区域)
        """
        # 计算一阶导数 (差分)
        diff = np.gradient(hist)
        
        threshold_idx = self.bins - 1
        found = False
        
        # 从右向左扫描 (从 255 -> 0)
        # 寻找导数从正变为非正的点，这就是 Bump 的左脚
        # 必须确保在右侧确实有 Bump (即当前扫描点右侧导数 > 0)
        for i in range(self.bins - 2, int(self.bins * 0.2), -1):
            if diff[i] <= 0:
                # 检查: 该点右侧是否是上升坡?
                # 简单的抗噪检查：看右侧紧邻的一个点是否大于0
                if diff[i+1] > 0:
                    threshold_idx = i
                    found = True
                    break
        
        if not found:
            # 如果没找到，说明可能没有明显高光，返回最大值(即无掩膜)
            return 255
            
        return threshold_idx

    def _region_growing_descent(self, gray_img, spike_mask, limit_threshold):
        """
        论文 3.4: Specular lobe detection (Intensity Descent)
        严格实现: 只要亮度下降幅度 > limit_threshold，就继续扩张
        """
        H, W = gray_img.shape
        full_mask = spike_mask.copy()
        
        # 使用 BFS 队列进行区域生长
        # queue存储 (y, x)
        ys, xs = np.where(spike_mask > 0)
        queue = deque(zip(ys, xs))
        
        # 4-邻域偏移
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        
        # 标记是否已访问 (在 mask 中为 1 的即为已处理/反光)
        # 注意：为了性能，直接修改 full_mask 作为 visited 记录
        
        while queue:
            cy, cx = queue.popleft()
            current_val = gray_img[cy, cx]
            
            for dy, dx in directions:
                ny, nx = cy + dy, cx + dx
                
                # 边界检查
                if 0 <= ny < H and 0 <= nx < W:
                    # 如果尚未被标记为反光
                    if full_mask[ny, nx] == 0:
                        neighbor_val = gray_img[ny, nx]
                        
                        # 核心逻辑: Intensity Descent
                        # 条件1: 必须是下降的 (Neighbor < Current)
                        # 条件2: 下降幅度必须大于阈值 (Diff > Threshold)
                        # 论文原文: "decrease in intensity is larger than a pre-determined threshold"
                        drop = current_val - neighbor_val
                        
                        if drop > limit_threshold:
                            full_mask[ny, nx] = 1
                            queue.append((ny, nx))
                            
        return full_mask

    def process(self, img_np):
        """
        主流程
        img_np: [3, H, W], uint8
        """
        # 转换为 float 计算
        img_float = img_np.astype(np.float32)
        
        # 1. 图像增强
        enhanced_gray = self._enhance_image(img_float) # [H, W] float
        
        # 2. 直方图去噪
        # 统计直方图 (0-255)
        hist, bins_edges = np.histogram(enhanced_gray, bins=self.bins, range=(0, 255))
        denoised_hist = self._visushrink_denoising(hist)
        
        # 3. 检测 Spike 阈值
        spike_thresh_val = self._find_spike_threshold(denoised_hist)
        
        # 生成 Spike Mask
        spike_mask = (enhanced_gray > spike_thresh_val).astype(np.uint8)
        
        # 4. Lobe 检测 (Intensity Descent)
        # 计算阈值 (Eq. 7): 1% of total variation
        # 这里用原始灰度图做下降分析，还是用增强图？
        # 论文 3.4 节提到 "identify the pixels... in the image"，且 Eq 7 使用 RGB 计算。
        # 通常直接在原始图像的灰度图上做下降比较准确，因为增强图改变了分布。
        # 这里我们计算原始图像的灰度图用于区域生长。
        original_gray = np.mean(img_float, axis=0)
        total_variation = np.max(original_gray) - np.min(original_gray)
        descent_threshold = total_variation / 100.0
        
        final_reflection_mask = self._region_growing_descent(original_gray, spike_mask, descent_threshold)
        
        # 5. 生成有效性掩膜 (反光=0, 正常=1)
        validity_mask = (1 - final_reflection_mask).astype(np.uint8)
        
        return validity_mask

import torch
class ReflectionMasker():

    def __init__(self):
        super().__init__()


    def __call__(self, X, temperature=20.0):
        # 1. 物理计算反光概率 (不变)
        X = (X -X.min()) / (X.max() - X.min())
        Y = (0.299 * X[:, 0:1]**2.2 + 0.587 * X[:, 1:2]**2.2 + 0.114 * X[:, 2:3]**2.2) ** (1/2.2)
        max_c, _ = X.max(dim=1, keepdim=True)
        min_c, _ = X.min(dim=1, keepdim=True)          
        chroma = (max_c - min_c)
        
        weight_luma = torch.sigmoid((Y - 0.5) * temperature)
        weight_chroma = 1.0 - torch.sigmoid((chroma - 0.15) * temperature)
        reflection_prob = weight_luma * weight_chroma 
        
        # 2. 生成置信度 Mask (1=有效, 0=反光)
        confidence_mask = 1.0 - reflection_prob
        confidence_mask[confidence_mask < 0.5] = 0
        confidence_mask[confidence_mask >= 0.5] = 1
        # plt.imshow(confidence_mask[0, 0].detach().cpu().numpy())
        # plt.show()
        
        return confidence_mask.squeeze(0).squeeze(0)

def main():
    # --- 配置路径 ---
    input_dir = r"/data/WangJH/dataset/final_dataset/train/SimCol3D/RGB"       # 输入 .npy [3, H, W]
    output_dir = r"/data/WangJH/dataset/final_dataset/train/SimCol3D/MASK"        # 输出 .npy [H, W]
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # 初始化检测器
    detector = ReflectionMasker()
    
    files = sorted(glob.glob(os.path.join(input_dir, "*.npy")))
    print(f"Found {len(files)} files.")

    for file_path in tqdm(files, desc="Processing"):
        try:
            # 1. 读取
            img_data = torch.from_numpy(np.load(file_path)) # [3, H, W]
            
            if img_data.shape[0] != 3:
                print(f"Skipping {file_path}, shape mismatch: {img_data.shape}")
                continue
                
            # 2. 计算 (完全在 CPU 上进行，因为涉及到 BFS 和 DWT)
            mask = detector(img_data.unsqueeze(0))
            mask = np.asarray(mask).astype(np.float16)
            
            # 3. 保存
            file_name = Path(file_path).stem
            save_name = f"{file_name}_mask.npy"
            np.save(os.path.join(output_dir, save_name), mask)
            
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()