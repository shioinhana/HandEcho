import sys
import cv2
import os
from ultralytics import YOLO
from PyQt5.QtWidgets import QApplication, QLabel, QMainWindow, QVBoxLayout,QComboBox
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer, Qt
from PyQt5 import uic
from PyQt5.QtWidgets import QSlider, QDoubleSpinBox
from PyQt5.QtWidgets import QWidget, QPushButton
from PyQt5.QtCore import QUrl
from PyQt5.QtWidgets import QFileDialog

# 获取脚本目录
current_dir = os.path.dirname(os.path.abspath(__file__))

class YoloCameraApp(QMainWindow):
    def __init__(self, model_path="best.pt"):#所有的初始化
        super().__init__()
        
        
        # 加载 UI
        ui_path = os.path.join(current_dir, "win.ui")  
        uic.loadUi(ui_path, self)
            
        self.setWindowTitle("YOLOv8 实时手势识别")
            
        # 加载模型
        self.model = YOLO(model_path)

        # 初始化摄像头
        self.cap = cv2.VideoCapture(0)  # 默认摄像头

        # 获取 camera_label 控件
        self.camera_label = self.findChild(QLabel, "camera_label")

        # 获取 conf 控件
        self.conf_slider = self.findChild(QSlider, "confSlider")
        self.conf_spinbox = self.findChild(QDoubleSpinBox, "confSpinBox")

        # 获取模型选择下拉框
        self.model_combo = self.findChild(QComboBox, "modelComboBox")

        # 扫描当前目录下的 .pt 文件
        self.pt_files = [f for f in os.listdir(current_dir) if f.endswith(".pt")]
        self.model_combo.addItems(self.pt_files)

        # 设置当前选中模型（比如默认的 best.pt）
        current_model_name = os.path.basename(model_path)
        if current_model_name in self.pt_files:
            self.model_combo.setCurrentText(current_model_name)

        # 设置默认值范围（可以根据需要微调）
        self.conf_slider.setRange(1, 100)
        self.conf_spinbox.setRange(0.01, 1.0)
        self.conf_spinbox.setSingleStep(0.01)

        # 初始同步
        self.conf_slider.setValue(40)
        self.conf_spinbox.setValue(0.4)

        # 连接信号
        self.model_combo.currentTextChanged.connect(self.change_model)
        self.conf_slider.valueChanged.connect(self.sync_spinbox)
        self.conf_spinbox.valueChanged.connect(self.sync_slider)
        self.file_button = self.findChild(QPushButton, "fileButton")
        self.camera_button = self.findChild(QPushButton, "cameraButton")

        if self.file_button:
            self.file_button.clicked.connect(self.select_image_and_detect)
        if self.camera_button:
            self.camera_button.clicked.connect(self.activate_camera)
        
        self.review_button = self.findChild(QPushButton, "review")
        if self.review_button:
            self.review_button.clicked.connect(self.open_video_review)

        self.answer_button = self.findChild(QPushButton, "answer")
        if self.answer_button:
            self.answer_button.clicked.connect(self.show_image_viewer)

        if left_hand == 1:  # 进入左手分支
            self.findChild(QLabel, "flag3").setText("左转")  # 修改文字为左转
        elif right_hand == 1:  # 进入右手分支
            self.findChild(QLabel, "flag3").setText("右转")  # 修改文字为右转

        # 定时器：每 30ms 更新一帧
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)
    
    def change_model(self, model_name):#更改模型按钮
        model_path = os.path.join(current_dir, model_name)
        try:
            self.model = YOLO(model_path)
            print(f"模型已切换为：{model_name}")
        except Exception as e:
            print(f"模型加载失败：{e}")

    
    def select_image_and_detect(self):#图像识别模式按钮
        # 暂停摄像头
        self.timer.stop()

        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Image Files (*.png *.jpg *.bmp)")
        if file_path:
            image = cv2.imread(file_path)
            if image is None:
                print("无法读取图片")
                return

            # 推理
            conf_value = self.conf_spinbox.value()
            results = self.model.predict(image, imgsz=640, conf=conf_value, verbose=False)[0]

            # 统计检测结果
            boxes = results.boxes
            detected_count = len(boxes)

            # 构建显示文本
            text = f"共检测到 {detected_count} 个目标："
            for i, box in enumerate(boxes):
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                name = self.model.names[cls_id]
                text += f"{i + 1}. 类别：{name}，置信度：{conf:.2f}"

            # 显示在 QLabel 上
            self.statistic_label.setText(text)


            # 绘制识别框
            for box in results.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                label = f"{self.model.names[cls_id]} {conf:.2f}"
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(image, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape
            qt_image = QImage(rgb_image.data, w, h, ch * w, QImage.Format_RGB888)
            self.camera_label.setPixmap(QPixmap.fromImage(qt_image))

    def activate_camera(self):#打开摄像头按钮（从图像识别模式）
        self.timer.start(30)

    def open_video_review(self):  # 重播题目按钮
        self.timer.stop()  # 暂停摄像头更新

        video_path = os.path.join(current_dir, "test.mp4")
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("无法打开视频文件")
            self.timer.start(10)
            return

        cv2.destroyAllWindows()  # 清理旧窗口
        window_name = "Press q to exit"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            cv2.imshow(window_name, frame)
            if cv2.waitKey(30) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        self.timer.start(10)


    def show_image_viewer(self):#标答查看器
        print("点击了 answer 按钮")
        self.viewer = ImageViewer()
        self.viewer.show()

    def sync_spinbox(self, value):#conf控制台
        self.conf_spinbox.setValue(value / 100)

    def sync_slider(self, value):#conf控制台
        self.conf_slider.setValue(int(value * 100))

    def update_frame(self):#帧抓取
        ret, frame = self.cap.read()
        if not ret:
            return

        # 推理
        conf_value = self.conf_spinbox.value()
        results = self.model.predict(frame, imgsz=640, conf=conf_value, verbose=False)[0]

        # 可视化结果
        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = f"{self.model.names[cls_id]} {conf:.2f}"#识别标签

            # 坐标
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # 转换为 Qt 图像显示
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.camera_label.setPixmap(QPixmap.fromImage(qt_image))
        cls_ids = [int(box.cls[0]) for box in results.boxes]

        # 构建状态栏文本信息
        boxes = results.boxes
        text = f"共检测到 {len(boxes)} 个目标："
        for i, box in enumerate(boxes):
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            name = self.model.names[cls_id]
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            text += f"{i + 1}. 类别：{name}，置信度：{conf:.2f}"

        # 设置状态栏文本
        self.statistic_label.setText(text)


        # 动态标识，你已经答对**了！！！
        if right_hand == 1:  # 进入右手分支
            if 0 in cls_ids or 1 in cls_ids:
                self.findChild(QLabel, "flag1").setStyleSheet("color: green; font-weight: bold;")
            if 2 in cls_ids or 3 in cls_ids:
                self.findChild(QLabel, "flag2").setStyleSheet("color: green; font-weight: bold;")
            if 4 in cls_ids and 5 in cls_ids:  # clsid4和clsid5都检测到了才变绿
                self.findChild(QLabel, "flag3").setStyleSheet("color: green; font-weight: bold;")
            if 8 in cls_ids:
                self.findChild(QLabel, "flag4").setStyleSheet("color: green; font-weight: bold;")

        elif left_hand == 1:  # 进入左手分支
            if 0 in cls_ids or 1 in cls_ids:
                self.findChild(QLabel, "flag1").setStyleSheet("color: green; font-weight: bold;")
            if 2 in cls_ids or 3 in cls_ids:
                self.findChild(QLabel, "flag2").setStyleSheet("color: green; font-weight: bold;")
            if 6 in cls_ids and 7 in cls_ids:  # clsid6和clsid7都检测到了才变绿
                self.findChild(QLabel, "flag3").setStyleSheet("color: green; font-weight: bold;")
            if 8 in cls_ids:
                self.findChild(QLabel, "flag4").setStyleSheet("color: green; font-weight: bold;")
                

    def closeEvent(self, event):
        self.cap.release()
        event.accept()

class ImageViewer(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("图片查看器")
        self.setFixedSize(400, 500)  # 小窗口类似扫雷

        # 获取图片目录的相对路径
        self.image_dir = os.path.join(current_dir, "image")
        self.image_paths = [os.path.join(self.image_dir, f"{i}.png") for i in range(9)]
        self.image_names = [
            "lefthere", "righthere", "leftstraight", "rightstraight",
            "leftone", "lefttwo", "rightone", "righttwo", "cross"
        ]

        self.index = 0

        self.layout = QVBoxLayout()

        self.label_name = QLabel(self.image_names[self.index], self)
        self.label_name.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.label_name)

        self.image_label = QLabel(self)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.image_label)

        self.prev_button = QPushButton("上一张")
        self.next_button = QPushButton("下一张")
        self.prev_button.clicked.connect(self.show_prev)
        self.next_button.clicked.connect(self.show_next)
        self.layout.addWidget(self.prev_button)
        self.layout.addWidget(self.next_button)

        self.setLayout(self.layout)
        self.update_image()

    def show_image_viewer(self):
        print("点击了 answer 按钮")
        self.viewer = ImageViewer()
        self.viewer.show()

    def update_image(self):
        image_path = self.image_paths[self.index]
        pixmap = QPixmap(image_path).scaled(250, 250, Qt.KeepAspectRatio)
        self.image_label.setPixmap(pixmap)
        self.label_name.setText(self.image_names[self.index])

    def show_prev(self):
        if self.index > 0:
            self.index -= 1
            self.update_image()

    def show_next(self):
        if self.index < len(self.image_paths) - 1:
            self.index += 1
            self.update_image()

class HandSelectionWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("请观看手语视频后选择您的惯用手，进入主界面根据提示作答")
        self.setFixedSize(800, 500)

        # 问候语
        self.label = QLabel("请请观看手语视频后选择您的惯用手，进入主界面根据提示作答", self)
        self.label.setAlignment(Qt.AlignCenter)

        # 左右手选择按钮
        self.left_button = QPushButton("左手", self)
        self.right_button = QPushButton("右手", self)
        self.open_video_button = QPushButton("播放题目", self)

        button_style = '''
        QPushButton {
            font-family: "Microsoft YaHei";
            font-size: 14px;
            font-weight: bold;
            color: black;
            text-align: center center;
            padding-left: 5px;
            padding-right: 5px;
            padding-top: 4px;
            padding-bottom: 4px;
            border-style: solid;
            border-width: 0px;
            border-color: rgba(255, 255, 255, 255);
            border-radius: 3px;
            background-color: rgba(48,148,243,0);
        }

        QPushButton:focus {
            outline: none;
        }

        QPushButton::pressed {
            font-family: "Microsoft YaHei";
            font-size: 14px;
            font-weight: bold;
            color: rgb(200,200,200);
            text-align: center center;
            padding-left: 5px;
            padding-right: 5px;
            padding-top: 4px;
            padding-bottom: 4px;
            border-style: solid;
            border-width: 0px;
            border-color: rgba(255, 255, 255, 255);
            border-radius: 3px;
            background-color: #bf513b;
        }

        QPushButton::disabled {
            font-family: "Microsoft YaHei";
            font-size: 14px;
            font-weight: bold;
            color: rgb(200,200,200);
            text-align: center center;
            padding-left: 5px;
            padding-right: 5px;
            padding-top: 4px;
            padding-bottom: 4px;
            border-style: solid;
            border-width: 0px;
            border-color: rgba(255, 255, 255, 255);
            border-radius: 3px;
            background-color: #bf513b;
        }

        QPushButton::hover {
            border-style: solid;
            border-width: 0px;
            border-radius: 0px;
            background-color: rgba(48,148,243,80);
        }
        '''

        # 设置样式
        self.left_button.setStyleSheet(button_style)
        self.right_button.setStyleSheet(button_style)
        self.open_video_button.setStyleSheet(button_style)

        # 布局
        layout = QVBoxLayout()
        layout.addWidget(self.label)
        layout.addWidget(self.left_button)
        layout.addWidget(self.open_video_button)
        layout.addWidget(self.right_button)

        self.setLayout(layout)

        # 连接按钮的事件
        self.left_button.clicked.connect(self.select_left)
        self.right_button.clicked.connect(self.select_right)
        self.open_video_button.clicked.connect(self.open_video_review)

    def select_left(self):
        # 设置左手为 1，右手为 0
        global left_hand, right_hand
        left_hand = 1                  
        right_hand = 0
        self.close()
        
    def select_right(self):
        # 设置右手为 1，左手为 0
        global left_hand, right_hand
        left_hand = 0
        right_hand = 1
        self.close()

    def open_video_review(self):  # 播放题目按钮

        video_path = os.path.join(current_dir, "test.mp4")
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("无法打开视频文件")
            self.timer.start(10)
            return

        cv2.destroyAllWindows()  # 清理旧窗口
        window_name = "Press q to exit"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            cv2.imshow(window_name, frame)
            if cv2.waitKey(30) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

    


if __name__ == "__main__":
    app = QApplication(sys.argv)

    # 创建并显示手部选择窗口
    left_hand = 0
    right_hand = 0
    hand_selection_window = HandSelectionWindow()
    hand_selection_window.show()
    app.exec_()  # 运行事件循环直到用户选择完毕

    window = YoloCameraApp(model_path=os.path.join(current_dir, "best.pt"))
    window.show()
    sys.exit(app.exec_())


