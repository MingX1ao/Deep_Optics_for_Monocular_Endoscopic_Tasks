import os
import glob
import numpy as np
import cv2
from tqdm import tqdm
from pathlib import Path

class PaperInpainter:
    """
    基于论文 "Automatic Segmentation and Inpainting of Specular Highlights for Endoscopic Imaging"
    第5节提出的 Inpainting 算法。
    """
    def __init__(self, sample_radius=4, blur_sigma=8, blend_dist=19):
        """
        Args:
            sample_radius (int): 论文中用于采样周围颜色的圆盘半径（论文提及 2-4 像素）。
            blur_sigma (int): 论文指定的高斯模糊 Sigma 值，用于生成背景层（论文使用 8）。
            blend_dist (int): 混合权重的最大衰减距离 d_max（论文使用 19）。
        """
        self.sample_radius = sample_radius
        self.blur_sigma = blur_sigma
        self.blend_dist = blend_dist

    def process(self, img_np, mask_np):
        """
        Args:
            img_np: [3, H, W], uint8, 原始RGB
            mask_np: [H, W], uint8, 0=反光(需修复), 1=正常
        Returns:
            [3, H, W], uint8, 修复后图像
        """
        # 1. 格式转换 [3, H, W] -> [H, W, 3]
        img_hwc = img_np.transpose(1, 2, 0).copy()
        H, W, _ = img_hwc.shape

        # 2. 准备 Mask
        # 你的定义: 0=反光, 1=正常。
        # 算法逻辑: 需要一个 binary mask，其中 1 (255) 表示高光区域。
        highlight_mask = (mask_np == 0).astype(np.uint8) * 255
        
        # --- 第一级：平滑填充 (Smooth Filling)  ---
        # 目的：用高光周围的非高光像素的“质心颜色”（平均色）填充高光区域。
        
        # 复制一份图像用于填充
        filled_img = img_hwc.copy()
        
        # 查找所有高光区域的轮廓
        # 使用 external 只检索外轮廓，处理速度更快
        contours, _ = cv2.findContours(highlight_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 定义膨胀核，用于确定采样区域
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.sample_radius*2+1, self.sample_radius*2+1))

        for cnt in contours:
            # 创建当前这个高光斑点的 Mask
            single_blob_mask = np.zeros((H, W), dtype=np.uint8)
            cv2.drawContours(single_blob_mask, [cnt], -1, 255, -1)
            
            # 确定采样区域（ROI）：
            # 逻辑：(当前斑点膨胀) - (当前斑点) = 斑点周围的一圈环形区域
            # 同时必须排除掉其他的反光区域 (使用 highlight_mask 控制)
            dilated_blob = cv2.dilate(single_blob_mask, kernel)
            
            # 采样环 = 膨胀区域 AND (非当前斑点) AND (非全局高光)
            # 这样确保取色取的是干净的组织，而不是隔壁的反光
            ring_mask = cv2.bitwise_and(dilated_blob, cv2.bitwise_not(single_blob_mask))
            ring_mask = cv2.bitwise_and(ring_mask, cv2.bitwise_not(highlight_mask))
            
            # 计算采样区域的平均颜色
            # 如果斑点在边缘或者周围全是反光，可能导致 countNonZero 为 0
            if cv2.countNonZero(ring_mask) > 0:
                mean_val = cv2.mean(img_hwc, mask=ring_mask)[:3] # 返回 (B,G,R,A) 取前三
            else:
                # 降级方案：如果周围取不到色（极少见），就取整个图片的均值，或者保持原样
                mean_val = cv2.mean(img_hwc, mask=(mask_np==1).astype(np.uint8))[:3]

            # 用计算出的平均色填充该高光区域
            cv2.drawContours(filled_img, [cnt], -1, mean_val, -1)

        # --- 第二级：加权混合 (Weighted Blending) [cite: 241, 244] ---
        # 目的：消除填充区域的硬边缘。
        # 论文方法：对填充图进行强高斯模糊，然后根据距离权重与原图融合。

        # 1. 创建平滑背景图 c_sm 
        # 对填充后的图像应用强高斯滤波 (sigma=8)
        # kernel size 通常设为 0，OpenCV 会根据 sigma 自动计算 (约 6*sigma + 1)
        smooth_img = cv2.GaussianBlur(filled_img, (0, 0), sigmaX=self.blur_sigma, sigmaY=self.blur_sigma)

        # 2. 计算权重掩膜 m(x) [cite: 246]
        # 我们需要计算每个像素到最近高光区域的距离。
        # 输入必须是反转的 mask (0=高光, 1=背景) 用于 distanceTransform
        # dist_map 中，高光区域内部距离为 0，越往外距离越大
        inv_highlight_mask = cv2.bitwise_not(highlight_mask)
        dist_map = cv2.distanceTransform(inv_highlight_mask, cv2.DIST_L2, 5)

        # 论文使用 Logistic Decay 函数 [cite: 247-248]
        # 这里我们实现一个等效的平滑过渡：
        # 距离 0 (高光内部) -> 权重 1.0 (使用平滑图)
        # 距离 >= blend_dist (远处) -> 权重 0.0 (使用原图)
        # 过渡区使用 Cosine 或线性衰减模拟论文的 S 曲线
        
        # 归一化距离到 [0, 1]
        normalized_dist = np.clip(dist_map / self.blend_dist, 0, 1)
        
        # 计算权重 alpha (1.0 在高光处，0.0 在远处)
        # 使用余弦衰减来模拟 S-curve，比线性更自然，效果接近论文的 logistic
        alpha_mask = 0.5 * (1 + np.cos(normalized_dist * np.pi))
        
        # 强制高光内部权重为 1.0 (因为 distanceTransform 在物体内部也是 0，但在边缘可能不完美)
        # 直接把高光区域的 alpha 设为 1
        alpha_mask[highlight_mask == 255] = 1.0
        
        # 扩展维度以便广播: [H, W] -> [H, W, 3]
        alpha_expanded = alpha_mask[:, :, np.newaxis]

        # 3. 最终融合 [cite: 285]
        # c_inp = m * c_sm + (1 - m) * c_original
        res_hwc = alpha_expanded * smooth_img + (1.0 - alpha_expanded) * img_hwc
        
        # 转回 uint8
        res_hwc = np.clip(res_hwc, 0, 255).astype(np.uint8)
        
        # 3. 转回 [3, H, W]
        res_chw = res_hwc.transpose(2, 0, 1)
        
        return res_chw

def main():
    # --- 配置路径 ---
    rgb_dir = r"/data/WangJH/dataset/final_dataset/train/BLENDER/RGB"
    mask_dir = r"/data/WangJH/dataset/final_dataset/train/BLENDER/MASK"
    output_dir = r"/data/WangJH/dataset/final_dataset/train/BLENDER/CLEAN"
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # 初始化论文算法
    # 论文推荐参数: radius=2~4, sigma=8, blend_dist=19
    inpainter = PaperInpainter(sample_radius=4, blur_sigma=15, blend_dist=15)
    
    files = sorted(glob.glob(os.path.join(rgb_dir, "*.npy")))
    print(f"Found {len(files)} images.")

    for rgb_path in tqdm(files, desc="Inpainting (Paper Method)"):
        try:
            name = Path(rgb_path).stem
            mask_path = os.path.join(mask_dir, f"{name}_mask.npy")
            
            if not os.path.exists(mask_path):
                continue
                
            # 读取
            img = np.load(rgb_path)
            mask = np.load(mask_path)
            
            # 处理
            res = inpainter.process(img, mask)
            
            # 保存
            save_path = os.path.join(output_dir, f"{name}_inpainted.npy")
            np.save(save_path, res)
            
        except Exception as e:
            print(f"Error processing {rgb_path}: {e}")

if __name__ == "__main__":
    main()