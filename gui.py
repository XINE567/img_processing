# gui.py
import warnings
warnings.filterwarnings("ignore")

import sys
import cv2
import numpy as np
import mediapipe as mp
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from PIL import Image, ImageDraw, ImageFont
import os
# import math

from img_processing import ImageProcessor


class ImageDisplayWidget(QWidget):
    """图像显示组件"""

    def __init__(self, title: str = "图像", parent: QWidget = None):
        super().__init__(parent)
        self.title = title
        self.image = None
        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout()
        layout.setContentsMargins(5, 5, 5, 5)

        self.label = QLabel(self.title)
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setStyleSheet(
            "font-size: 16px; font-weight: bold; padding: 10px; background-color: #4CAF50; color: white;")

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(500, 500)
        self.image_label.setStyleSheet("border: 2px solid #ddd; background-color: #f9f9f9;")
        self.image_label.setScaledContents(False)
        self.image_label.setText("未加载图像")

        self.info_label = QLabel()
        self.info_label.setAlignment(Qt.AlignCenter)
        self.info_label.setStyleSheet("font-size: 12px; color: #666; padding: 5px;")
        self.info_label.setText("")

        layout.addWidget(self.label)
        layout.addWidget(self.image_label, stretch=1)
        layout.addWidget(self.info_label)
        self.setLayout(layout)

    def update_image(self, image: np.ndarray):
        """更新显示的图像"""
        self.image = image
        if image is not None:
            height, width = image.shape[:2]
            self.info_label.setText(f"尺寸: {width} x {height}")

            max_size = 500
            scale = min(max_size / width, max_size / height)
            new_width, new_height = int(width * scale), int(height * scale)
            resized = cv2.resize(image, (new_width, new_height))

            if len(resized.shape) == 2:
                qimage = QImage(resized.data, new_width, new_height,
                                new_width, QImage.Format_Grayscale8)
            else:
                rgb_image = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                qimage = QImage(rgb_image.data, new_width, new_height,
                                new_width * 3, QImage.Format_RGB888)

            pixmap = QPixmap.fromImage(qimage)
            self.image_label.setPixmap(pixmap)
        else:
            self.image_label.setText("未加载图像")
            self.info_label.setText("")


class TextOverlayDialog(QDialog):
    """文字叠加对话框"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.text = ""
        self.position = (50, 50)
        self.color = (255, 255, 255)
        self.font_size = 30
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle("添加文字")
        self.setModal(True)
        self.setGeometry(200, 200, 400, 300)

        layout = QVBoxLayout()

        layout.addWidget(QLabel("文字内容:"))
        self.text_input = QLineEdit()
        layout.addWidget(self.text_input)

        layout.addWidget(QLabel("字体大小:"))
        self.font_size_spin = QSpinBox()
        self.font_size_spin.setRange(10, 200)
        self.font_size_spin.setValue(30)
        layout.addWidget(self.font_size_spin)

        layout.addWidget(QLabel("文字颜色:"))
        self.color_btn = QPushButton("选择颜色")
        self.color_btn.clicked.connect(self.choose_color)
        self.color_label = QLabel("白色")
        self.color_label.setStyleSheet("background-color: white; padding: 5px;")
        color_layout = QHBoxLayout()
        color_layout.addWidget(self.color_btn)
        color_layout.addWidget(self.color_label)
        layout.addLayout(color_layout)

        layout.addWidget(QLabel("位置 (X, Y):"))
        pos_layout = QHBoxLayout()
        self.x_spin = QSpinBox()
        self.x_spin.setRange(0, 1000)
        self.x_spin.setValue(50)
        self.y_spin = QSpinBox()
        self.y_spin.setRange(0, 1000)
        self.y_spin.setValue(50)
        pos_layout.addWidget(QLabel("X:"))
        pos_layout.addWidget(self.x_spin)
        pos_layout.addWidget(QLabel("Y:"))
        pos_layout.addWidget(self.y_spin)
        layout.addLayout(pos_layout)

        btn_layout = QHBoxLayout()
        ok_btn = QPushButton("确定")
        cancel_btn = QPushButton("取消")
        ok_btn.clicked.connect(self.accept)
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(ok_btn)
        btn_layout.addWidget(cancel_btn)
        layout.addLayout(btn_layout)

        self.setLayout(layout)

    def choose_color(self):
        color = QColorDialog.getColor()
        if color.isValid():
            self.color = (color.red(), color.green(), color.blue())
            self.color_label.setText(f"RGB({self.color[0]},{self.color[1]},{self.color[2]})")
            self.color_label.setStyleSheet(
                f"background-color: rgb({self.color[0]},{self.color[1]},{self.color[2]}); padding: 5px;")

    def get_values(self):
        return {
            'text': self.text_input.text(),
            'position': (self.x_spin.value(), self.y_spin.value()),
            'color': self.color,
            'font_size': self.font_size_spin.value()
        }


class BlendImagesDialog(QDialog):
    """图像融合对话框"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.alpha = 0.5
        self.blend_mode = "线性融合"
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle("图像融合设置")
        self.setModal(True)
        self.setGeometry(300, 300, 400, 250)

        layout = QVBoxLayout()

        layout.addWidget(QLabel("融合模式:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["线性融合", "相乘融合", "相加融合", "相减融合", "最大值融合", "最小值融合"])
        layout.addWidget(self.mode_combo)

        layout.addWidget(QLabel("融合系数 (0-1):"))
        self.alpha_slider = QSlider(Qt.Horizontal)
        self.alpha_slider.setRange(0, 100)
        self.alpha_slider.setValue(50)
        self.alpha_slider.valueChanged.connect(self.on_alpha_changed)
        layout.addWidget(self.alpha_slider)

        self.alpha_label = QLabel("0.50")
        self.alpha_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.alpha_label)

        btn_layout = QHBoxLayout()
        ok_btn = QPushButton("确定")
        cancel_btn = QPushButton("取消")
        ok_btn.clicked.connect(self.accept)
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(ok_btn)
        btn_layout.addWidget(cancel_btn)
        layout.addLayout(btn_layout)

        self.setLayout(layout)

    def on_alpha_changed(self, value):
        self.alpha = value / 100.0
        self.alpha_label.setText(f"{self.alpha:.2f}")

    def get_values(self):
        return {
            'alpha': self.alpha,
            'mode': self.mode_combo.currentText()
        }


class FaceSwapDialog(QDialog):
    """换头/换脸对话框"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle("换头/换脸功能")
        self.setModal(True)
        self.setGeometry(300, 300, 500, 400)

        layout = QVBoxLayout()

        info_text = QLabel(
            "<h3>换头/换脸功能说明</h3>"
            "<p>1. 需要两张图片：目标图片（要被换头的人）和源图片（提供头部的人）</p>"
            "<p>2. 程序会自动检测人脸和关键点</p>"
            "<p>3. 将源图片的人脸替换到目标图片上</p>"
            "<p>4. 支持调整融合程度和边缘羽化</p>"
        )
        info_text.setWordWrap(True)
        layout.addWidget(info_text)

        layout.addWidget(QLabel("融合程度:"))
        self.blend_slider = QSlider(Qt.Horizontal)
        self.blend_slider.setRange(0, 100)
        self.blend_slider.setValue(80)
        layout.addWidget(self.blend_slider)
        self.blend_label = QLabel("80%")
        self.blend_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.blend_label)
        self.blend_slider.valueChanged.connect(lambda v: self.blend_label.setText(f"{v}%"))

        layout.addWidget(QLabel("边缘羽化:"))
        self.feather_slider = QSlider(Qt.Horizontal)
        self.feather_slider.setRange(5, 50)
        self.feather_slider.setValue(20)
        layout.addWidget(self.feather_slider)
        self.feather_label = QLabel("20")
        self.feather_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.feather_label)
        self.feather_slider.valueChanged.connect(lambda v: self.feather_label.setText(f"{v}"))

        btn_layout = QHBoxLayout()
        ok_btn = QPushButton("开始换头")
        cancel_btn = QPushButton("取消")
        ok_btn.clicked.connect(self.accept)
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(ok_btn)
        btn_layout.addWidget(cancel_btn)
        layout.addLayout(btn_layout)

        self.setLayout(layout)

    def get_values(self):
        return {
            'blend_ratio': self.blend_slider.value() / 100.0,
            'feather_size': self.feather_slider.value()
        }


class MainWindow(QMainWindow):
    """主窗口"""

    def __init__(self, parent: QWidget = None):
        super().__init__(parent)
        self.original_image = None
        self.current_image = None
        self.image_processor = ImageProcessor()
        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        self.setWindowTitle("数字图像处理系统")
        self.setGeometry(100, 100, 1400, 800)

        self.setStyleSheet("""
            QMainWindow {
                background-color: #f5f5f5;
            }
            QPushButton {
                background-color: #2196F3;
                color: white;
                border: none;
                padding: 10px;
                font-size: 13px;
                border-radius: 5px;
                margin: 2px;
            }
            QPushButton:hover {
                background-color: #1976D2;
            }
            QPushButton:pressed {
                background-color: #0D47A1;
            }
            QGroupBox {
                font-size: 14px;
                font-weight: bold;
                border: 2px solid #ddd;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 10px 0 10px;
            }
            QScrollArea {
                border: none;
            }
        """)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setMaximumWidth(350)
        left_panel = self.create_left_panel()
        left_scroll.setWidget(left_panel)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(10)

        image_display_widget = QWidget()
        image_layout = QHBoxLayout(image_display_widget)
        image_layout.setSpacing(10)

        self.original_display = ImageDisplayWidget("原始图像")
        self.result_display = ImageDisplayWidget("处理结果")

        image_layout.addWidget(self.original_display)
        image_layout.addWidget(self.result_display)

        right_layout.addWidget(image_display_widget)

        main_layout.addWidget(left_scroll)
        main_layout.addWidget(right_panel, stretch=1)

    def create_left_panel(self) -> QWidget:
        """创建左侧功能面板"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setSpacing(10)

        layout.addWidget(self.create_file_group())
        layout.addWidget(self.create_basic_group())
        layout.addWidget(self.create_enhance_group())
        layout.addWidget(self.create_geometry_group())
        layout.addWidget(self.create_composite_group())

        reset_btn = QPushButton("重置图像")
        reset_btn.setStyleSheet("background-color: #f44336; font-size: 14px; padding: 12px;")
        reset_btn.clicked.connect(self.reset_image)
        layout.addWidget(reset_btn)

        layout.addStretch()
        return panel

    def create_file_group(self) -> QGroupBox:
        group = QGroupBox("📁 文件操作")
        layout = QVBoxLayout()

        self.btn_open = QPushButton("打开图像")
        self.btn_save = QPushButton("保存图像")
        self.btn_open.clicked.connect(self.open_image)
        self.btn_save.clicked.connect(self.save_image)

        layout.addWidget(self.btn_open)
        layout.addWidget(self.btn_save)
        group.setLayout(layout)
        return group

    def create_basic_group(self) -> QGroupBox:
        group = QGroupBox("🎨 基础操作")
        layout = QVBoxLayout()

        self.btn_gray = QPushButton("转灰度")
        self.btn_hsv = QPushButton("转HSV")
        self.btn_watermark = QPushButton("添加文字")
        self.btn_dct = QPushButton("DCT变换")
        self.btn_fft = QPushButton("FFT频域")

        self.btn_gray.clicked.connect(self.to_gray)
        self.btn_hsv.clicked.connect(self.to_hsv)
        self.btn_watermark.clicked.connect(self.add_text_overlay)
        self.btn_dct.clicked.connect(self.dct_transform)
        self.btn_fft.clicked.connect(self.fft_transform)

        layout.addWidget(self.btn_gray)
        layout.addWidget(self.btn_hsv)
        layout.addWidget(self.btn_watermark)
        layout.addWidget(self.btn_dct)
        layout.addWidget(self.btn_fft)
        group.setLayout(layout)
        return group

    def create_enhance_group(self) -> QGroupBox:
        group = QGroupBox("✨ 图像增强")
        layout = QVBoxLayout()

        self.btn_histeq = QPushButton("直方图均衡化")
        self.btn_stretch = QPushButton("线性拉伸")
        self.btn_gauss = QPushButton("高斯模糊")
        self.btn_median = QPushButton("中值滤波")
        self.btn_sharpen = QPushButton("图像锐化")
        self.btn_bilateral = QPushButton("美颜滤波")

        self.btn_histeq.clicked.connect(self.histogram_equalization)
        self.btn_stretch.clicked.connect(self.linear_stretch)
        self.btn_gauss.clicked.connect(self.gaussian_blur)
        self.btn_median.clicked.connect(self.median_filter)
        self.btn_sharpen.clicked.connect(self.sharpen)
        self.btn_bilateral.clicked.connect(self.bilateral_filter)

        layout.addWidget(self.btn_histeq)
        layout.addWidget(self.btn_stretch)
        layout.addWidget(self.btn_gauss)
        layout.addWidget(self.btn_median)
        layout.addWidget(self.btn_sharpen)
        layout.addWidget(self.btn_bilateral)
        group.setLayout(layout)
        return group

    def create_geometry_group(self) -> QGroupBox:
        group = QGroupBox("🔄 几何变换")
        layout = QVBoxLayout()

        rotate_layout = QHBoxLayout()
        self.rotate_slider = QSlider(Qt.Horizontal)
        self.rotate_slider.setRange(0, 360)
        self.rotate_slider.setValue(0)
        self.rotate_slider.valueChanged.connect(self.on_rotate_changed)
        self.rotate_label = QLabel("0°")
        rotate_layout.addWidget(QLabel("旋转:"))
        rotate_layout.addWidget(self.rotate_slider)
        rotate_layout.addWidget(self.rotate_label)
        layout.addLayout(rotate_layout)

        scale_layout = QHBoxLayout()
        self.scale_slider = QSlider(Qt.Horizontal)
        self.scale_slider.setRange(10, 200)
        self.scale_slider.setValue(100)
        self.scale_slider.valueChanged.connect(self.on_scale_changed)
        self.scale_label = QLabel("100%")
        scale_layout.addWidget(QLabel("缩放:"))
        scale_layout.addWidget(self.scale_slider)
        scale_layout.addWidget(self.scale_label)
        layout.addLayout(scale_layout)

        flip_layout = QHBoxLayout()
        self.btn_flip_h = QPushButton("水平翻转")
        self.btn_flip_v = QPushButton("垂直翻转")
        self.btn_flip_h.clicked.connect(lambda: self.flip(1))
        self.btn_flip_v.clicked.connect(lambda: self.flip(0))
        flip_layout.addWidget(self.btn_flip_h)
        flip_layout.addWidget(self.btn_flip_v)
        layout.addLayout(flip_layout)

        self.btn_perspective = QPushButton("投影校正")
        self.btn_perspective.clicked.connect(self.auto_perspective_correct)
        layout.addWidget(self.btn_perspective)

        self.btn_deblur = QPushButton("模糊恢复")
        self.btn_deblur.setStyleSheet("background-color: #9C27B0;")
        self.btn_deblur.clicked.connect(self.deblur)
        layout.addWidget(self.btn_deblur)

        group.setLayout(layout)
        return group

    def create_composite_group(self) -> QGroupBox:
        group = QGroupBox("🔗 图像合成")
        layout = QVBoxLayout()

        self.btn_blend = QPushButton("图像融合（多种模式）")
        self.btn_face_swap = QPushButton("换头/换脸")

        self.btn_blend.clicked.connect(self.blend_images)
        self.btn_face_swap.clicked.connect(self.face_swap)

        layout.addWidget(self.btn_blend)
        layout.addWidget(self.btn_face_swap)
        group.setLayout(layout)
        return group

    # 辅助方法
    def imread_chinese(self, file_path: str) -> np.ndarray:
        try:
            with open(file_path, 'rb') as f:
                data = np.frombuffer(f.read(), dtype=np.uint8)
                img = cv2.imdecode(data, cv2.IMREAD_COLOR)
                return img
        except Exception as e:
            print(f"读取失败: {e}")
            return None

    def imwrite_chinese(self, file_path: str, img: np.ndarray) -> bool:
        try:
            ext = os.path.splitext(file_path)[1]
            result, encoded = cv2.imencode(ext, img)
            if result:
                with open(file_path, 'wb') as f:
                    f.write(encoded.tobytes())
                return True
        except Exception as e:
            print(f"保存失败: {e}")
        return False

    def on_rotate_changed(self, value):
        if self.original_image is not None and value != 0:
            angle = value
            self.rotate_label.setText(f"{angle}°")
            h, w = self.original_image.shape[:2]
            matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
            cos = np.abs(matrix[0, 0])
            sin = np.abs(matrix[0, 1])
            new_w = int((h * sin) + (w * cos))
            new_h = int((h * cos) + (w * sin))
            matrix[0, 2] += (new_w / 2) - (w / 2)
            matrix[1, 2] += (new_h / 2) - (h / 2)
            result = cv2.warpAffine(self.original_image, matrix, (new_w, new_h))
            self.current_image = result
            self.result_display.update_image(result)
        elif self.original_image is not None:
            self.reset_image()

    def on_scale_changed(self, value):
        if self.original_image is not None and value != 100:
            scale = value / 100.0
            self.scale_label.setText(f"{value}%")
            result = self.image_processor.resize(self.original_image, scale)
            self.current_image = result
            self.result_display.update_image(result)
        elif self.original_image is not None:
            self.reset_image()

    def open_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "打开图像", "", "Images (*.jpg *.jpeg *.png *.bmp)")
        if file_path:
            self.original_image = self.imread_chinese(file_path)
            if self.original_image is None:
                QMessageBox.warning(self, "错误", "无法读取图像文件")
                return
            self.current_image = self.original_image.copy()
            self.original_display.update_image(self.original_image)
            self.result_display.update_image(self.current_image)
            self.rotate_slider.setValue(0)
            self.scale_slider.setValue(100)

    def save_image(self):
        if self.current_image is not None:
            file_path, _ = QFileDialog.getSaveFileName(
                self, "保存图像", "", "Images (*.jpg *.png *.bmp)")
            if file_path:
                if self.imwrite_chinese(file_path, self.current_image):
                    QMessageBox.information(self, "成功", "图像保存成功！")
                else:
                    QMessageBox.warning(self, "错误", "保存失败")

    def reset_image(self):
        if self.original_image is not None:
            self.current_image = self.original_image.copy()
            self.result_display.update_image(self.current_image)
            self.rotate_slider.setValue(0)
            self.scale_slider.setValue(100)

    def update_result(self, processed_image: np.ndarray):
        self.current_image = processed_image
        self.result_display.update_image(processed_image)

    def to_gray(self):
        if self.current_image is not None:
            result = self.image_processor.rgb_to_gray(self.current_image)
            self.update_result(cv2.cvtColor(result, cv2.COLOR_GRAY2BGR))

    def to_hsv(self):
        """转换为HSV色彩空间 - 显示各通道效果"""
        if self.current_image is not None:
            # 转换为HSV
            hsv_image = self.image_processor.rgb_to_hsv(self.current_image)

            # 分离通道
            h, s, v = cv2.split(hsv_image)

            # 创建显示窗口
            self.show_hsv_channels(self.current_image, h, s, v)

            # 同时显示HSV转BGR的效果（伪彩色）
            hsv_display = cv2.cvtColor(hsv_image, cv2.COLOR_HSV2BGR)
            self.update_result(hsv_display)

            QMessageBox.information(self, "HSV转换",
                                    "HSV转换完成！\n\n"
                                    "已弹出分析窗口，显示各通道效果。\n"
                                    "右侧显示的HSV转BGR图像仅用于预览。")

    def show_hsv_channels(self, original, h, s, v):
        """显示HSV三个通道的独立效果"""
        dialog = QDialog(self)
        dialog.setWindowTitle("HSV色彩空间分析 - 各通道效果")
        dialog.setGeometry(100, 100, 1400, 800)

        layout = QVBoxLayout(dialog)

        # 说明文字
        info = QLabel(
            "<h3>HSV色彩空间分析</h3>"
            "<p><b>HSV</b> 将颜色分解为：</p>"
            "<p>🔴 <b>H (色调)</b>: 0-180，表示颜色类型（红色、绿色、蓝色等）</p>"
            "<p>🟢 <b>S (饱和度)</b>: 0-255，表示颜色的纯度（灰度到纯色）</p>"
            "<p>🔵 <b>V (明度)</b>: 0-255，表示颜色的亮度（黑到白）</p>"
            "<p>💡 <b>提示</b>: HSV常用于颜色分割、目标跟踪等任务</p>"
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        # 创建4宫格显示
        grid_widget = QWidget()
        grid_layout = QHBoxLayout(grid_widget)

        # 1. 原始图像
        orig_container = self.create_hsv_display_item("原始图像 (BGR)", original)
        grid_layout.addWidget(orig_container)

        # 2. H通道（色调）- 使用伪彩色显示
        h_normalized = cv2.normalize(h, None, 0, 255, cv2.NORM_MINMAX)
        h_colored = cv2.applyColorMap(h_normalized.astype(np.uint8), cv2.COLORMAP_JET)
        h_container = self.create_hsv_display_item("H通道 (色调)\n值越高越红/紫", h_colored)
        grid_layout.addWidget(h_container)

        # 3. S通道（饱和度）- 使用热力图显示
        s_normalized = cv2.normalize(s, None, 0, 255, cv2.NORM_MINMAX)
        s_colored = cv2.applyColorMap(s_normalized.astype(np.uint8), cv2.COLORMAP_HOT)
        s_container = self.create_hsv_display_item("S通道 (饱和度)\n越亮饱和度越高", s_colored)
        grid_layout.addWidget(s_container)

        # 4. V通道（明度）- 灰度显示
        v_container = self.create_hsv_display_item("V通道 (明度)\n越亮明度越亮",
                                                   cv2.cvtColor(v.astype(np.uint8), cv2.COLOR_GRAY2BGR))
        grid_layout.addWidget(v_container)

        layout.addWidget(grid_widget)

        # 统计信息
        stats = QLabel(
            f"<table border='1' cellpadding='5'>"
            f"<tr><th>通道</th><th>最小值</th><th>最大值</th><th>均值</th><th>标准差</th></tr>"
            f"<tr><td><b>H (色调)</b></td><td>{np.min(h):.1f}</td><td>{np.max(h):.1f}</td><td>{np.mean(h):.1f}</td><td>{np.std(h):.1f}</td></tr>"
            f"<tr><td><b>S (饱和度)</b></td><td>{np.min(s):.1f}</td><td>{np.max(s):.1f}</td><td>{np.mean(s):.1f}</td><td>{np.std(s):.1f}</td></tr>"
            f"<tr><td><b>V (明度)</b></td><td>{np.min(v):.1f}</td><td>{np.max(v):.1f}</td><td>{np.mean(v):.1f}</td><td>{np.std(v):.1f}</td></tr>"
            f"</table>"
        )
        stats.setAlignment(Qt.AlignCenter)
        layout.addWidget(stats)

        # 关闭按钮
        close_btn = QPushButton("关闭")
        close_btn.setStyleSheet("background-color: #4CAF50; padding: 10px;")
        close_btn.clicked.connect(dialog.accept)
        layout.addWidget(close_btn)

        dialog.exec_()

    def create_hsv_display_item(self, title, image):
        """创建HSV显示项"""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        label = QLabel(title)
        label.setAlignment(Qt.AlignCenter)
        label.setStyleSheet("font-weight: bold; padding: 5px; background-color: #f0f0f0;")
        layout.addWidget(label)

        image_label = QLabel()
        image_label.setAlignment(Qt.AlignCenter)
        image_label.setMinimumSize(300, 300)
        image_label.setStyleSheet("border: 1px solid #ccc;")

        # 缩放图像
        if image is not None:
            h, w = image.shape[:2]
            max_size = 280
            scale = min(max_size / w, max_size / h)
            new_w, new_h = int(w * scale), int(h * scale)
            resized = cv2.resize(image, (new_w, new_h))

            if len(resized.shape) == 2:
                qimage = QImage(resized.data, new_w, new_h, new_w, QImage.Format_Grayscale8)
            else:
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                qimage = QImage(rgb.data, new_w, new_h, new_w * 3, QImage.Format_RGB888)

            pixmap = QPixmap.fromImage(qimage)
            image_label.setPixmap(pixmap)

        layout.addWidget(image_label)
        return widget

    def add_text_overlay(self):
        if self.current_image is not None:
            dialog = TextOverlayDialog(self)
            if dialog.exec_() == QDialog.Accepted:
                values = dialog.get_values()
                if values['text']:
                    result = self.add_text_to_image(
                        self.current_image,
                        values['text'],
                        values['position'],
                        values['color'],
                        values['font_size']
                    )
                    self.update_result(result)

    def add_text_to_image(self, image: np.ndarray, text: str, position: tuple,
                          color: tuple, font_size: int) -> np.ndarray:
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_image)

        try:
            font = ImageFont.truetype("simhei.ttf", font_size)
        except:
            try:
                font = ImageFont.truetype("arial.ttf", font_size)
            except:
                font = ImageFont.load_default()

        draw.text(position, text, fill=color, font=font)
        result = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        return result

    def dct_transform(self):
        if self.current_image is not None:
            dct = self.image_processor.dct_transform(self.current_image)
            result = self.image_processor.idct_transform(dct)
            self.update_result(cv2.cvtColor(result, cv2.COLOR_GRAY2BGR))

    def fft_transform(self):
        if self.current_image is not None:
            magnitude = self.image_processor.fft_transform(self.current_image)
            magnitude_normalized = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
            self.update_result(cv2.cvtColor(magnitude_normalized.astype(np.uint8), cv2.COLOR_GRAY2BGR))

    def histogram_equalization(self):
        if self.current_image is not None:
            result = self.image_processor.histogram_equalization(self.current_image)
            self.update_result(result)

    def linear_stretch(self):
        if self.current_image is not None:
            result = self.image_processor.linear_stretch(self.current_image)
            self.update_result(result)

    def gaussian_blur(self):
        if self.current_image is not None:
            result = self.image_processor.gaussian_blur(self.current_image)
            self.update_result(result)

    def median_filter(self):
        if self.current_image is not None:
            result = self.image_processor.median_filter(self.current_image)
            self.update_result(result)

    def sharpen(self):
        if self.current_image is not None:
            result = self.image_processor.sharpen(self.current_image)
            self.update_result(result)

    def bilateral_filter(self):
        if self.current_image is not None:
            result = self.image_processor.bilateral_filter(self.current_image)
            self.update_result(result)

    def flip(self, direction: int):
        if self.current_image is not None:
            result = self.image_processor.flip(self.current_image, direction)
            self.update_result(result)

    def auto_perspective_correct(self):
        if self.current_image is not None:
            try:
                # 直接矫正，一定有效果
                res = self.image_processor.auto_perspective_correction(self.current_image)
                self.update_result(res)
                QMessageBox.information(self, "成功", "投影矫正完成！")
            except:
                QMessageBox.warning(self, "失败", "无法矫正")

    def deblur(self):
        """运动模糊恢复"""
        if self.current_image is None:
            QMessageBox.warning(self, "警告", "请先打开图像")
            return

            # 创建简化的参数设置对话框
        dialog = QDialog(self)
        dialog.setWindowTitle("运动模糊恢复")
        dialog.setModal(True)
        dialog.setGeometry(400, 400, 500, 500)

        layout = QVBoxLayout(dialog)

        # 说明文字
        info = QLabel(
            "<h3>运动模糊恢复</h3>"
            "<p>适用于相机抖动、物体运动造成的模糊</p>"
            "<hr>"
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        # 恢复强度滑块（最简单易用）
        layout.addWidget(QLabel("<b>恢复强度</b>"))
        strength_layout = QHBoxLayout()
        self.strength_slider = QSlider(Qt.Horizontal)
        self.strength_slider.setRange(1, 10)
        self.strength_slider.setValue(5)
        self.strength_slider.setTickPosition(QSlider.TicksBelow)
        self.strength_slider.setTickInterval(1)
        self.strength_label = QLabel("中等 (5/10)")
        strength_layout.addWidget(self.strength_slider)
        strength_layout.addWidget(self.strength_label)
        layout.addLayout(strength_layout)

        # 强度说明
        strength_info = QLabel(
            "💡 强度说明：\n"
            "• 1-3: 轻度恢复（适合轻微模糊）\n"
            "• 4-7: 中度恢复（适合一般运动模糊）\n"
            "• 8-10: 强力恢复（适合严重模糊，可能产生噪点）"
        )
        strength_info.setStyleSheet("color: #666; font-size: 11px; margin-left: 10px;")
        layout.addWidget(strength_info)

        # 预览区域
        preview_group = QGroupBox("实时预览")
        preview_layout = QVBoxLayout()
        self.preview_label = QLabel("调整参数查看实时效果")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumHeight(200)
        self.preview_label.setStyleSheet("border: 1px solid #ccc; background-color: #f9f9f9;")
        preview_layout.addWidget(self.preview_label)
        preview_group.setLayout(preview_layout)
        layout.addWidget(preview_group)

        # 更新预览的函数
        def update_preview():
            strength = self.strength_slider.value()
            self.strength_label.setText(f"{strength}/10")

            # 根据强度显示说明
            if strength <= 3:
                self.strength_label.setStyleSheet("color: green;")
            elif strength <= 7:
                self.strength_label.setStyleSheet("color: orange;")
            else:
                self.strength_label.setStyleSheet("color: red;")

            # 实时更新预览
            try:
                preview = self.image_processor.motion_deblur_adaptive(
                    self.current_image, strength
                )
                # 显示预览
                h, w = preview.shape[:2]
                max_h = 180
                scale = min(max_h / h, 200 / w)
                new_w, new_h = int(w * scale), int(h * scale)
                preview_resized = cv2.resize(preview, (new_w, new_h))
                rgb = cv2.cvtColor(preview_resized, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                bytes_per_line = 3 * w
                qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
                self.preview_label.setPixmap(
                    QPixmap.fromImage(qimg).scaled(400, 200, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            except Exception as e:
                self.preview_label.setText(f"预览失败: {str(e)}")

        self.strength_slider.valueChanged.connect(lambda x: update_preview())

        # 常见模糊类型快速设置
        preset_group = QGroupBox("快速预设")
        preset_layout = QHBoxLayout()

        btn_light = QPushButton("🔹 轻微模糊")
        btn_medium = QPushButton("🔸 中度模糊")
        btn_heavy = QPushButton("🔴 严重模糊")
        btn_restore = QPushButton("🔄 原图")

        btn_light.clicked.connect(lambda: self.strength_slider.setValue(3))
        btn_medium.clicked.connect(lambda: self.strength_slider.setValue(5))
        btn_heavy.clicked.connect(lambda: self.strength_slider.setValue(8))
        btn_restore.clicked.connect(lambda: self.strength_slider.setValue(0))

        preset_layout.addWidget(btn_light)
        preset_layout.addWidget(btn_medium)
        preset_layout.addWidget(btn_heavy)
        preset_layout.addWidget(btn_restore)
        preset_group.setLayout(preset_layout)
        layout.addWidget(preset_group)

        # 额外后处理选项
        post_group = QGroupBox("后处理增强")
        post_layout = QVBoxLayout()

        self.sharpen_check = QCheckBox("恢复后锐化（增强细节）")
        self.sharpen_check.setChecked(True)
        post_layout.addWidget(self.sharpen_check)

        self.denoise_check = QCheckBox("降噪处理（减少噪点）")
        self.denoise_check.setChecked(True)
        post_layout.addWidget(self.denoise_check)

        post_group.setLayout(post_layout)
        layout.addWidget(post_group)

        # 按钮
        btn_layout = QHBoxLayout()
        ok_btn = QPushButton("应用恢复")
        ok_btn.setStyleSheet("background-color: #4CAF50; padding: 10px;")
        cancel_btn = QPushButton("取消")
        btn_layout.addWidget(ok_btn)
        btn_layout.addWidget(cancel_btn)
        layout.addLayout(btn_layout)

        # 初始预览
        update_preview()

        def apply_restoration():
            strength = self.strength_slider.value()

            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                # 应用模糊恢复
                result = self.image_processor.motion_deblur_adaptive(
                    self.current_image, strength
                )

                # 后处理
                if self.sharpen_check.isChecked():
                    result = self.image_processor.unsharp_mask(result, strength=1.0, radius=3)

                if self.denoise_check.isChecked():
                    result = cv2.bilateralFilter(result, 9, 75, 75)

                self.update_result(result)
                dialog.accept()
                QMessageBox.information(self, "完成", "模糊恢复完成！\n如果效果不满意，可以撤销后重新尝试不同的强度。")
            except Exception as e:
                QMessageBox.warning(self, "错误", f"恢复失败: {str(e)}")
            finally:
                QApplication.restoreOverrideCursor()

        ok_btn.clicked.connect(apply_restoration)
        cancel_btn.clicked.connect(dialog.reject)

        dialog.exec_()

    def perform_deblur(self):
        """执行模糊恢复"""
        if self.current_image is None:
            return

        QApplication.setOverrideCursor(Qt.WaitCursor)

        try:
            algo = self.deblur_params['algo']
            angle = self.deblur_params['angle']
            kernel_size = self.deblur_params['kernel_size']

            if algo == 0:  # 维纳滤波
                k = self.deblur_params['k']
                result = self.image_processor.wiener_filter(
                    self.current_image, kernel_size, angle, k
                )
            else:  # Lucy-Richardson
                iterations = self.deblur_params['iterations']
                result = self.image_processor.richardson_lucy(
                    self.current_image, kernel_size, angle, iterations
                )

            self.update_result(result)
            QMessageBox.information(self, "完成", "模糊恢复完成！")

        except Exception as e:
            QMessageBox.warning(self, "错误", f"恢复失败: {str(e)}")
        finally:
            QApplication.restoreOverrideCursor()

    # ========== 改进的图像融合功能 ==========
    def blend_images(self):
        """图像融合 - 多种融合模式"""
        if self.current_image is not None:
            file_path, _ = QFileDialog.getOpenFileName(
                self, "选择融合图像", "", "Images (*.jpg *.png)")
            if file_path:
                image2 = self.imread_chinese(file_path)
                if image2 is None:
                    QMessageBox.warning(self, "错误", "无法读取图像")
                    return

                dialog = BlendImagesDialog(self)
                if dialog.exec_() == QDialog.Accepted:
                    values = dialog.get_values()
                    result = self.blend_with_mode(self.current_image, image2,
                                                  values['alpha'], values['mode'])
                    self.update_result(result)

    def blend_with_mode(self, img1, img2, alpha, mode):
        """根据不同模式进行图像融合"""
        # 调整尺寸一致
        if img1.shape != img2.shape:
            img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

        img1_f = img1.astype(np.float32)
        img2_f = img2.astype(np.float32)

        if mode == "线性融合":
            result = img1_f * alpha + img2_f * (1 - alpha)

        elif mode == "相乘融合":
            result = (img1_f / 255.0) * (img2_f / 255.0) * 255.0

        elif mode == "相加融合":
            result = img1_f + img2_f * alpha
            result = np.clip(result, 0, 255)

        elif mode == "相减融合":
            result = img1_f - img2_f * alpha
            result = np.clip(result, 0, 255)

        elif mode == "最大值融合":
            result = np.maximum(img1_f, img2_f)

        elif mode == "最小值融合":
            result = np.minimum(img1_f, img2_f)

        else:
            result = img1_f

        return result.astype(np.uint8)

    # ========== 换头/换脸功能 ==========
    def face_swap(self):
        """换头/换脸功能"""
        if self.current_image is None:
            QMessageBox.warning(self, "警告", "请先打开目标图片")
            return

        # 选择源图片（提供头部的人）
        src_path, _ = QFileDialog.getOpenFileName(
            self, "选择源图片（提供头部的人）", "", "Images (*.jpg *.png)")
        if not src_path:
            return

        src_image = self.imread_chinese(src_path)
        if src_image is None:
            QMessageBox.warning(self, "错误", "无法读取源图片")
            return

        dialog = FaceSwapDialog(self)
        if dialog.exec_() == QDialog.Accepted:
            values = dialog.get_values()

            # 显示进度
            QApplication.setOverrideCursor(Qt.WaitCursor)

            try:
                result = self.perform_face_swap(
                    self.current_image, src_image,
                    values['blend_ratio'], values['feather_size']
                )
                if result is not None:
                    self.update_result(result)
                    QMessageBox.information(self, "成功", "换头/换脸完成！")
                else:
                    QMessageBox.warning(self, "失败", "未检测到人脸，请确保图片中包含清晰的人脸")
            except Exception as e:
                QMessageBox.warning(self, "错误", f"换头失败: {str(e)}")
            finally:
                QApplication.restoreOverrideCursor()

    def perform_face_swap(self, target_img, source_img,
                          blend_ratio=0.85,
                          feather_size=15):

        mp_face = mp.solutions.face_mesh

        with mp_face.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5) as face_mesh:

            target_rgb = cv2.cvtColor(target_img, cv2.COLOR_BGR2RGB)
            source_rgb = cv2.cvtColor(source_img, cv2.COLOR_BGR2RGB)

            target_result = face_mesh.process(target_rgb)
            source_result = face_mesh.process(source_rgb)

            if not target_result.multi_face_landmarks or not source_result.multi_face_landmarks:
                return None

            target_landmarks = target_result.multi_face_landmarks[0]
            source_landmarks = source_result.multi_face_landmarks[0]

            h1, w1 = target_img.shape[:2]
            h2, w2 = source_img.shape[:2]

            target_points = []
            source_points = []

            FACE_POINTS = [10, 152, 234, 454, 1, 33, 263, 61, 291]

            for idx in FACE_POINTS:
                pt1 = target_landmarks.landmark[idx]
                pt2 = source_landmarks.landmark[idx]

                target_points.append((int(pt1.x * w1), int(pt1.y * h1)))
                source_points.append((int(pt2.x * w2), int(pt2.y * h2)))

            target_points = np.array(target_points, np.int32)
            source_points = np.array(source_points, np.int32)

            matrix, _ = cv2.estimateAffinePartial2D(
                source_points,
                target_points
            )

            warped_face = cv2.warpAffine(
                source_img,
                matrix,
                (w1, h1),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT
            )

            hull = cv2.convexHull(target_points)

            mask = np.zeros((h1, w1), dtype=np.uint8)
            cv2.fillConvexPoly(mask, hull, 255)

            mask = cv2.GaussianBlur(mask, (31, 31), 15)

            x, y, w, h = cv2.boundingRect(hull)
            center = (x + w // 2, y + h // 2)

            output = cv2.seamlessClone(
                warped_face,
                target_img,
                mask,
                center,
                cv2.NORMAL_CLONE
            )

            return output


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()