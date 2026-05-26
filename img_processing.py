# img_processing.py
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from typing import List, Tuple, Any


class ImageProcessor:
    """图像处理核心类 - 所有算法实现"""

    @staticmethod
    def rgb_to_gray(image: np.ndarray) -> np.ndarray:
        """RGB转灰度"""
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def rgb_to_hsv(image: np.ndarray) -> np.ndarray:
        """RGB转HSV"""
        return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    @staticmethod
    def add_watermark(image: np.ndarray, text: str, position: Tuple[int, int] = (10, 10)) -> np.ndarray:
        """添加文字水印"""
        # 转换为PIL图像
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_image)
        try:
            # 尝试加载中文字体
            font = ImageFont.truetype("simhei.ttf", 30)
        except IOError:
            # 如果找不到指定字体，使用默认字体
            font = ImageFont.load_default()
        draw.text(position, text, fill=(255, 255, 255), font=font)
        # 转换回OpenCV格式
        result = np.array(pil_image)
        return cv2.cvtColor(result, cv2.COLOR_RGB2BGR)

    @staticmethod
    def dct_transform(image: np.ndarray) -> np.ndarray:
        """DCT变换"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        float_gray = np.float32(gray)
        dct = cv2.dct(float_gray)
        return dct

    @staticmethod
    def idct_transform(dct: np.ndarray) -> np.ndarray:
        """DCT逆变换"""
        idct = cv2.idct(dct)
        return np.uint8(idct)

    @staticmethod
    def fft_transform(image: np.ndarray) -> np.ndarray:
        """FFT频域变换"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1)
        return magnitude_spectrum

    @staticmethod
    def histogram_equalization(image):

        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=3.0,
            tileGridSize=(8, 8)
        )

        cl = clahe.apply(l)

        merged = cv2.merge((cl, a, b))

        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    @staticmethod
    def linear_stretch(image: np.ndarray) -> np.ndarray:
        """线性拉伸"""
        if len(image.shape) == 3:
            result_array = np.zeros_like(image)
            for i in range(3):
                min_val = np.min(image[:, :, i])
                max_val = np.max(image[:, :, i])
                if max_val - min_val != 0:
                    result_array[:, :, i] = (image[:, :, i] - min_val) * 255 / (max_val - min_val)
            return result_array.astype(np.uint8)
        else:
            min_val = np.min(image)
            max_val = np.max(image)
            if max_val - min_val != 0:
                return ((image - min_val) * 255 / (max_val - min_val)).astype(np.uint8)
            return image

    @staticmethod
    def gaussian_blur(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """高斯模糊"""
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 1.5)

    @staticmethod
    def median_filter(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """中值滤波"""
        return cv2.medianBlur(image, kernel_size)

    @staticmethod
    def sharpen(image):
        blurred = cv2.GaussianBlur(image, (0, 0), 3)

        result = cv2.addWeighted(
            image,
            1.8,
            blurred,
            -0.8,
            0
        )

        return result

    @staticmethod
    def bilateral_filter(image):

        smooth = cv2.bilateralFilter(image, 15, 80, 80)

        detail = cv2.detailEnhance(
            smooth,
            sigma_s=12,
            sigma_r=0.15
        )

        result = cv2.edgePreservingFilter(
            detail,
            flags=1,
            sigma_s=60,
            sigma_r=0.4
        )

        return result

    @staticmethod
    def rotate(image: np.ndarray, angle: float) -> np.ndarray:
        """旋转"""
        h, w = image.shape[:2]
        m = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
        return cv2.warpAffine(image, m, (w, h))

    @staticmethod
    def resize(image: np.ndarray, scale: float) -> np.ndarray:
        """缩放"""
        h, w = image.shape[:2]
        new_h, new_w = int(h * scale), int(w * scale)
        return cv2.resize(image, (new_w, new_h))

    @staticmethod
    def flip(image: np.ndarray, direction: int) -> np.ndarray:
        """翻转: 0=垂直, 1=水平, -1=两者"""
        return cv2.flip(image, direction)

    @staticmethod
    def auto_perspective_correction(image,
                                    strength=0.25):

        if image is None:
            return None

        if image.size == 0:
            return image

        h, w = image.shape[:2]

        # ======================
        # 1. 轻量镜头畸变修正
        # ======================

        focal_length = w

        center = (w / 2, h / 2)

        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float32)

        # barrel distortion correction
        distortion = np.array([
            -strength,
            strength * 0.3,
            0,
            0,
            0
        ], dtype=np.float32)

        corrected = cv2.undistort(
            image,
            camera_matrix,
            distortion
        )

        # ======================
        # 2. 轻量垂直透视补偿
        # ======================

        offset = int(w * 0.03 * strength)

        src = np.float32([
            [0, 0],
            [w, 0],
            [w, h],
            [0, h]
        ])

        dst = np.float32([
            [offset, 0],
            [w - offset, 0],
            [w, h],
            [0, h]
        ])

        matrix = cv2.getPerspectiveTransform(src, dst)

        corrected = cv2.warpPerspective(
            corrected,
            matrix,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT
        )

        # ======================
        # 3. 清晰度恢复
        # ======================

        blur = cv2.GaussianBlur(corrected, (0, 0), 2)

        corrected = cv2.addWeighted(
            corrected,
            1.2,
            blur,
            -0.2,
            0
        )

        # ======================
        # 4. 边缘保护增强
        # ======================

        corrected = cv2.detailEnhance(
            corrected,
            sigma_s=8,
            sigma_r=0.15
        )

        return corrected

    @staticmethod
    def blend_images(image1: np.ndarray, image2: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        """图像融合"""
        img2 = image2.copy()
        if image1.shape != img2.shape:
            img2 = cv2.resize(img2, (image1.shape[1], image1.shape[0]))
        return cv2.addWeighted(image1, alpha, img2, 1 - alpha, 0)

    @staticmethod
    def change_background(image: np.ndarray, background: np.ndarray, mask_roi: Any = None) -> np.ndarray:
        """换背景"""
        bg = background.copy()
        if mask_roi is None:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)[1]
        else:
            mask = mask_roi
        if bg.shape[:2] != image.shape[:2]:
            bg = cv2.resize(bg, (image.shape[1], image.shape[0]))
        mask_inv = cv2.bitwise_not(mask)
        foreground = cv2.bitwise_and(image, image, mask=mask)
        background_part = cv2.bitwise_and(bg, bg, mask=mask_inv)
        return cv2.add(foreground, background_part)

    @staticmethod
    def add_motion_blur(image: np.ndarray, kernel_size: int = 15, angle: int = 0) -> np.ndarray:
        """添加运动模糊（用于测试）"""
        center = kernel_size // 2
        kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)

        # 创建运动模糊核
        if angle == 0:
            kernel[center, :] = 1.0 / kernel_size
        elif angle == 90:
            kernel[:, center] = 1.0 / kernel_size
        elif angle == 45:
            for i in range(kernel_size):
                if center + i < kernel_size and center + i < kernel_size:
                    kernel[center + i, center + i] = 1.0 / kernel_size
                if center - i >= 0 and center - i >= 0:
                    kernel[center - i, center - i] = 1.0 / kernel_size
        else:
            # 一般角度
            rad = np.deg2rad(angle)
            for i in range(kernel_size):
                x = center + i * np.sin(rad)
                y = center + i * np.cos(rad)
                if 0 <= x < kernel_size and 0 <= y < kernel_size:
                    kernel[int(x), int(y)] = 1.0 / kernel_size

        blurred = cv2.filter2D(image, -1, kernel)
        return blurred

    @staticmethod
    def wiener_filter(image: np.ndarray, kernel_size: int = 15, angle: int = 0,
                      k: float = 0.01) -> np.ndarray:
        """维纳滤波 - 运动模糊恢复

        参数:
        - image: 输入图像
        - kernel_size: 模糊核大小
        - angle: 运动模糊角度
        - k: 噪声参数（越小恢复越强，但可能产生噪点）
        """
        if len(image.shape) == 3:
            # 彩色图像分别处理每个通道
            result = np.zeros_like(image)
            for i in range(3):
                result[:, :, i] = ImageProcessor.wiener_filter_single(
                    image[:, :, i], kernel_size, angle, k
                )
            return result
        else:
            return ImageProcessor.wiener_filter_single(image, kernel_size, angle, k)

    @staticmethod
    def wiener_filter_single(channel: np.ndarray, kernel_size: int, angle: int, k: float) -> np.ndarray:
        """单通道维纳滤波"""
        # 创建运动模糊核
        kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
        center = kernel_size // 2

        rad = np.deg2rad(angle)
        for i in range(kernel_size):
            x = int(center + (i - center) * np.sin(rad))
            y = int(center + (i - center) * np.cos(rad))
            if 0 <= x < kernel_size and 0 <= y < kernel_size:
                kernel[x, y] = 1.0

        # 归一化核
        if np.sum(kernel) > 0:
            kernel = kernel / np.sum(kernel)

        # 傅里叶变换
        img_fft = np.fft.fft2(channel.astype(np.float32))
        kernel_fft = np.fft.fft2(kernel, s=channel.shape)

        # 维纳滤波公式: F = G * conj(H) / (|H|^2 + K)
        kernel_fft_conj = np.conj(kernel_fft)
        power_spectrum = np.abs(kernel_fft) ** 2
        wiener_filter = kernel_fft_conj / (power_spectrum + k)

        # 应用滤波器
        result_fft = img_fft * wiener_filter
        result = np.fft.ifft2(result_fft).real

        # 裁剪到有效范围
        result = np.clip(result, 0, 255).astype(np.uint8)

        return result

    @staticmethod
    def richardson_lucy(image: np.ndarray, kernel_size: int = 15, angle: int = 0,
                        iterations: int = 10) -> np.ndarray:
        """Richardson-Lucy 反卷积（效果更好但较慢）

        参数:
        - image: 输入图像
        - kernel_size: 模糊核大小
        - angle: 运动模糊角度
        - iterations: 迭代次数（越多恢复越强，但可能产生伪影）
        """
        # 创建运动模糊核
        kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
        center = kernel_size // 2

        rad = np.deg2rad(angle)
        for i in range(kernel_size):
            x = int(center + (i - center) * np.sin(rad))
            y = int(center + (i - center) * np.cos(rad))
            if 0 <= x < kernel_size and 0 <= y < kernel_size:
                kernel[x, y] = 1.0

        if np.sum(kernel) > 0:
            kernel = kernel / np.sum(kernel)

        if len(image.shape) == 3:
            result = np.zeros_like(image)
            for i in range(3):
                result[:, :, i] = ImageProcessor.richardson_lucy_single(
                    image[:, :, i], kernel, iterations
                )
            return result
        else:
            return ImageProcessor.richardson_lucy_single(image, kernel, iterations)

    @staticmethod
    def richardson_lucy_single(channel: np.ndarray, kernel: np.ndarray,
                               iterations: int) -> np.ndarray:
        """单通道 Richardson-Lucy 反卷积"""
        img = channel.astype(np.float32) + 1e-8
        kernel = kernel / np.sum(kernel)

        # 翻转核
        kernel_flipped = np.flip(kernel)

        # 迭代恢复
        estimate = img.copy()

        for i in range(iterations):
            # 卷积估计图像
            conv = cv2.filter2D(estimate, -1, kernel)
            conv = np.maximum(conv, 1e-8)

            # 计算相对误差
            ratio = img / conv

            # 相关操作
            corr = cv2.filter2D(ratio, -1, kernel_flipped)

            # 更新估计
            estimate = estimate * corr

            # 防止数值溢出
            estimate = np.clip(estimate, 0, 255)

        return estimate.astype(np.uint8)

    @staticmethod
    def estimate_blur_parameters(image: np.ndarray) -> tuple:
        """估计运动模糊参数（简化的自动检测）"""
        # 计算图像梯度
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.sqrt(gx ** 2 + gy ** 2)

        # 根据模糊程度估计核大小
        blur_level = np.mean(magnitude)
        if blur_level < 10:
            kernel_size = 25
        elif blur_level < 20:
            kernel_size = 15
        else:
            kernel_size = 10

        # 简单估计角度（基于梯度方向）
        angle = np.rad2deg(np.arctan2(np.mean(gy), np.mean(gx)))
        angle = abs(angle)

        return kernel_size, int(angle)

    @staticmethod
    def motion_deblur_adaptive(image: np.ndarray, strength: int = 5) -> np.ndarray:
        """自适应运动模糊恢复（简化版，参数更容易调）

        参数:
        - image: 输入图像
        - strength: 恢复强度 1-10（1最弱，10最强）
        """
        if len(image.shape) == 3:
            result = np.zeros_like(image)
            for i in range(3):
                result[:, :, i] = ImageProcessor.motion_deblur_adaptive_single(
                    image[:, :, i], strength
                )
            return result
        else:
            return ImageProcessor.motion_deblur_adaptive_single(image, strength)

    @staticmethod
    def motion_deblur_adaptive_single(channel, strength):

        img = channel.astype(np.float32) / 255.0

        length = int(5 + strength * 2)
        angle = 0

        psf = np.zeros((length, length), dtype=np.float32)
        psf[length // 2, :] = 1
        psf /= psf.sum()

        psf_fft = np.fft.fft2(psf, s=img.shape)
        img_fft = np.fft.fft2(img)

        K = 0.002 / max(strength, 1)

        result_fft = np.conj(psf_fft) / (
                np.abs(psf_fft) ** 2 + K
        ) * img_fft

        result = np.abs(np.fft.ifft2(result_fft))

        result = np.clip(result, 0, 1)

        result = (result * 255).astype(np.uint8)

        result = cv2.fastNlMeansDenoising(result, None, 7, 7, 21)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        result = clahe.apply(result)

        result = cv2.detailEnhance(
            cv2.cvtColor(result, cv2.COLOR_GRAY2BGR),
            sigma_s=10,
            sigma_r=0.15
        )

        result = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)

        return result

    @staticmethod
    def unsharp_mask(image: np.ndarray, strength: float = 1.5, radius: int = 5) -> np.ndarray:
        """USM锐化（比普通锐化效果更好）

        参数:
        - image: 输入图像
        - strength: 锐化强度 (0.5-3.0)
        - radius: 模糊半径
        """
        # 高斯模糊
        blurred = cv2.GaussianBlur(image, (radius * 2 + 1, radius * 2 + 1), radius)

        # USM锐化
        result = cv2.addWeighted(image, 1 + strength, blurred, -strength, 0)
        result = np.clip(result, 0, 255).astype(np.uint8)

        return result