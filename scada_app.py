import sys
import os
import random
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import kagglehub

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QPushButton, QLabel,
    QVBoxLayout, QHBoxLayout, QGridLayout, QFileDialog,
    QTableWidget, QTableWidgetItem, QProgressBar, QGroupBox, QCheckBox
)
from PyQt5.QtGui import QPixmap, QFont
from PyQt5.QtCore import Qt, QTimer

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


def find_dataset_root(base_dir):
    for root, dirs, _ in os.walk(base_dir):
        if "Sedan" in dirs and "Truck" in dirs:
            return root
    return None


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = torch.load("vehicle_model.pth", map_location=device, weights_only=False)
CLASS_NAMES = checkpoint["class_names"]

model = models.resnet18(weights=None)
model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, len(CLASS_NAMES)))
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

inference_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

HEAVY_CLASSES = {"Big Truck", "Truck", "Van"}


def predict_vehicle(image_path):
    img = Image.open(image_path).convert("RGB")
    tensor = inference_transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    pred_idx = int(np.argmax(probs))
    return CLASS_NAMES[pred_idx], float(probs[pred_idx]) * 100.0


class ProcessWindow1(QWidget):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.setWindowTitle("process window 1 - camera and gate")
        self.resize(520, 400)

        layout = QVBoxLayout()
        title = QLabel("process 1: camera inspection and gate routing")
        title.setFont(QFont("Arial", 11, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        self.image_label = QLabel("waiting for vehicle")
        self.image_label.setFixedSize(300, 190)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("border: 2px solid #444; background-color: #1e1e1e; color: white;")
        layout.addWidget(self.image_label, alignment=Qt.AlignCenter)

        self.result_label = QLabel("class: --- | confidence: --- | fee: ---")
        self.result_label.setFont(QFont("Arial", 10, QFont.Bold))
        self.result_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.result_label)

        gates_layout = QHBoxLayout()
        self.gate_a_label = QLabel("lane a (passenger)\ngate closed")
        self.gate_a_label.setAlignment(Qt.AlignCenter)
        self.gate_a_label.setStyleSheet("background-color: #b71c1c; color: white; padding: 8px; font-weight: bold;")

        self.gate_b_label = QLabel("lane b (heavy)\ngate closed")
        self.gate_b_label.setAlignment(Qt.AlignCenter)
        self.gate_b_label.setStyleSheet("background-color: #b71c1c; color: white; padding: 8px; font-weight: bold;")

        gates_layout.addWidget(self.gate_a_label)
        gates_layout.addWidget(self.gate_b_label)
        layout.addLayout(gates_layout)

        btn_layout = QHBoxLayout()
        btn_next = QPushButton("next vehicle")
        btn_next.clicked.connect(self.controller.process_random_vehicle)
        btn_load = QPushButton("load image")
        btn_load.clicked.connect(self.load_manual_image)
        btn_layout.addWidget(btn_next)
        btn_layout.addWidget(btn_load)
        layout.addLayout(btn_layout)

        self.setLayout(layout)

    def load_manual_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "select image", "", "Images (*.jpg *.jpeg *.png)")
        if path:
            self.controller.process_image(path)

    def update_view(self, img_path, pred_class, confidence, is_heavy, tariff):
        pixmap = QPixmap(img_path).scaled(290, 180, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.image_label.setPixmap(pixmap)
        self.result_label.setText(f"class: {pred_class} | confidence: {confidence:.1f}% | fee: ${tariff}")

        if is_heavy:
            self.gate_a_label.setText("lane a (passenger)\ngate closed")
            self.gate_a_label.setStyleSheet("background-color: #b71c1c; color: white; padding: 8px; font-weight: bold;")
            self.gate_b_label.setText("lane b (heavy)\ngate open")
            self.gate_b_label.setStyleSheet("background-color: #1b5e20; color: white; padding: 8px; font-weight: bold;")
        else:
            self.gate_a_label.setText("lane a (passenger)\ngate open")
            self.gate_a_label.setStyleSheet("background-color: #1b5e20; color: white; padding: 8px; font-weight: bold;")
            self.gate_b_label.setText("lane b (heavy)\ngate closed")
            self.gate_b_label.setStyleSheet("background-color: #b71c1c; color: white; padding: 8px; font-weight: bold;")


class ProcessWindow2(QWidget):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.setWindowTitle("process window 2 - lanes and motors")
        self.resize(480, 340)

        layout = QVBoxLayout()
        title = QLabel("process 2: lane traffic and barrier motors")
        title.setFont(QFont("Arial", 11, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        self.lane_a_bar = QProgressBar()
        self.lane_a_bar.setMaximum(50)
        self.lane_b_bar = QProgressBar()
        self.lane_b_bar.setMaximum(50)

        layout.addWidget(QLabel("lane a count (max 50):"))
        layout.addWidget(self.lane_a_bar)
        layout.addWidget(QLabel("lane b count (max 50):"))
        layout.addWidget(self.lane_b_bar)

        self.motor_status = QLabel("motor a: 0 deg | motor b: 0 deg")
        self.motor_status.setFont(QFont("Arial", 10, QFont.Bold))
        self.motor_status.setStyleSheet("padding: 8px; background-color: #e3f2fd; border: 1px solid #90caf9;")
        layout.addWidget(self.motor_status)

        self.revenue_label = QLabel("total revenue: $0")
        self.revenue_label.setFont(QFont("Arial", 11, QFont.Bold))
        layout.addWidget(self.revenue_label)

        reset_btn = QPushButton("reset counters")
        reset_btn.clicked.connect(self.controller.reset_stats)
        layout.addWidget(reset_btn)

        self.setLayout(layout)

    def update_view(self, lane_a_count, lane_b_count, is_heavy, total_revenue):
        self.lane_a_bar.setValue(min(lane_a_count, 50))
        self.lane_b_bar.setValue(min(lane_b_count, 50))
        self.revenue_label.setText(f"total revenue: ${total_revenue}")
        if is_heavy:
            self.motor_status.setText("motor a: closed (0 deg) | motor b: open (90 deg)")
        else:
            self.motor_status.setText("motor a: open (90 deg) | motor b: closed (0 deg)")


class StatisticsWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("statistics window")
        self.resize(700, 480)

        layout = QVBoxLayout()
        title = QLabel("statistics and confidence plots")
        title.setFont(QFont("Arial", 11, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        self.figure = Figure(figsize=(7.0, 2.7))
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas)

        self.table = QTableWidget(len(CLASS_NAMES), 5)
        self.table.setHorizontalHeaderLabels(["class", "count", "mean (%)", "min (%)", "max (%)"])
        layout.addWidget(self.table)

        self.setLayout(layout)

    def update_charts(self, class_stats, conf_history):
        self.figure.clear()

        ax1 = self.figure.add_subplot(121)
        counts = [len(class_stats[c]) for c in CLASS_NAMES]
        if sum(counts) > 0:
            non_zero_labels = [c for c, cnt in zip(CLASS_NAMES, counts) if cnt > 0]
            non_zero_counts = [cnt for cnt in counts if cnt > 0]
            ax1.pie(non_zero_counts, labels=non_zero_labels, autopct='%1.0f%%', textprops={'fontsize': 7})
        ax1.set_title("class share", fontsize=10)

        ax2 = self.figure.add_subplot(122)
        if conf_history:
            ax2.plot(range(1, len(conf_history) + 1), conf_history, marker='o', color='#1976d2', linewidth=1.5)
            ax2.set_ylim(0, 105)
        ax2.set_title("confidence trend (%)", fontsize=10)
        ax2.set_xlabel("vehicle", fontsize=8)
        ax2.grid(True)

        self.figure.tight_layout()
        self.canvas.draw()

        for row, cls in enumerate(CLASS_NAMES):
            vals = class_stats[cls]
            cnt = len(vals)
            mean_v = f"{np.mean(vals):.1f}" if cnt > 0 else "0.0"
            min_v = f"{np.min(vals):.1f}" if cnt > 0 else "0.0"
            max_v = f"{np.max(vals):.1f}" if cnt > 0 else "0.0"
            self.table.setItem(row, 0, QTableWidgetItem(cls))
            self.table.setItem(row, 1, QTableWidgetItem(str(cnt)))
            self.table.setItem(row, 2, QTableWidgetItem(mean_v))
            self.table.setItem(row, 3, QTableWidgetItem(min_v))
            self.table.setItem(row, 4, QTableWidgetItem(max_v))


class PLCSimulationWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("plc simulation window")
        self.resize(580, 320)

        layout = QVBoxLayout()
        title = QLabel("plc simulation (inputs -> plc -> outputs)")
        title.setFont(QFont("Arial", 11, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        grid = QGridLayout()

        in_group = QGroupBox("plc inputs (di)")
        in_layout = QVBoxLayout()
        self.i0_0 = QCheckBox("I0.0 - power enable")
        self.i0_0.setChecked(True)
        self.i0_1 = QCheckBox("I0.1 - vehicle sensor")
        self.i0_2 = QCheckBox("I0.2 - heavy axle sensor")
        self.i0_3 = QCheckBox("I0.3 - emergency hold")
        for cb in (self.i0_0, self.i0_1, self.i0_2, self.i0_3):
            in_layout.addWidget(cb)
        in_group.setLayout(in_layout)

        cpu_label = QLabel("plc cpu\n\nstatus: run")
        cpu_label.setAlignment(Qt.AlignCenter)
        cpu_label.setStyleSheet("background-color: #263238; color: #00e676; font-weight: bold; padding: 14px; border: 2px solid #00e676;")

        out_group = QGroupBox("plc outputs (dq)")
        out_layout = QVBoxLayout()
        self.q0_0 = QLabel("Q0.0 - camera trigger: off")
        self.q0_1 = QLabel("Q0.1 - lane a motor: off")
        self.q0_2 = QLabel("Q0.2 - lane b motor: off")
        self.q0_3 = QLabel("Q0.3 - heavy beacon: off")
        for lbl in (self.q0_0, self.q0_1, self.q0_2, self.q0_3):
            lbl.setStyleSheet("padding: 5px; background-color: #cfd8dc; font-weight: bold;")
            out_layout.addWidget(lbl)
        out_group.setLayout(out_layout)

        grid.addWidget(in_group, 0, 0)
        grid.addWidget(cpu_label, 0, 1)
        grid.addWidget(out_group, 0, 2)
        layout.addLayout(grid)
        self.setLayout(layout)

    def update_plc_signals(self, is_heavy):
        if self.i0_3.isChecked() or not self.i0_0.isChecked():
            self.set_led(self.q0_0, "Q0.0 - camera trigger: off", False)
            self.set_led(self.q0_1, "Q0.1 - lane a motor: off", False)
            self.set_led(self.q0_2, "Q0.2 - lane b motor: off", False)
            self.set_led(self.q0_3, "Q0.3 - heavy beacon: off", False)
            return

        self.i0_1.setChecked(True)
        self.i0_2.setChecked(is_heavy)
        self.set_led(self.q0_0, "Q0.0 - camera trigger: on", True)

        if is_heavy:
            self.set_led(self.q0_1, "Q0.1 - lane a motor: off", False)
            self.set_led(self.q0_2, "Q0.2 - lane b motor: on", True)
            self.set_led(self.q0_3, "Q0.3 - heavy beacon: on", True)
        else:
            self.set_led(self.q0_1, "Q0.1 - lane a motor: on", True)
            self.set_led(self.q0_2, "Q0.2 - lane b motor: off", False)
            self.set_led(self.q0_3, "Q0.3 - heavy beacon: off", False)

    @staticmethod
    def set_led(label, text, active):
        label.setText(text)
        if active:
            label.setStyleSheet("padding: 5px; background-color: #2e7d32; color: white; font-weight: bold;")
        else:
            label.setStyleSheet("padding: 5px; background-color: #cfd8dc; color: black; font-weight: bold;")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ai portal - vehicle toll scada")
        self.resize(440, 380)

        downloaded_path = kagglehub.dataset_download("lyensoetanto/vehicle-images-dataset")
        self.dataset_root = find_dataset_root(downloaded_path)
        self.sample_images = []
        if self.dataset_root:
            for cls in CLASS_NAMES:
                folder = os.path.join(self.dataset_root, cls)
                for f in os.listdir(folder)[:30]:
                    if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                        self.sample_images.append(os.path.join(folder, f))

        self.class_stats = {c: [] for c in CLASS_NAMES}
        self.conf_history = []
        self.lane_a_count = 0
        self.lane_b_count = 0
        self.total_revenue = 0

        self.proc_win1 = ProcessWindow1(self)
        self.proc_win2 = ProcessWindow2(self)
        self.stat_win = StatisticsWindow()
        self.plc_win = PLCSimulationWindow()

        central = QWidget()
        layout = QVBoxLayout()

        header = QLabel("ai portal - vehicle toll scada")
        header.setFont(QFont("Arial", 13, QFont.Bold))
        header.setAlignment(Qt.AlignCenter)
        layout.addWidget(header)

        self.status_lbl = QLabel("status: standby")
        self.status_lbl.setAlignment(Qt.AlignCenter)
        self.status_lbl.setStyleSheet("background-color: #37474f; color: white; padding: 7px; font-weight: bold;")
        layout.addWidget(self.status_lbl)

        btn_p1 = QPushButton("process window 1 (camera and gate)")
        btn_p2 = QPushButton("process window 2 (lanes and motors)")
        btn_st = QPushButton("statistics window (charts and table)")
        btn_pl = QPushButton("plc simulation window (i/o signals)")

        for b in (btn_p1, btn_p2, btn_st, btn_pl):
            b.setMinimumHeight(35)
            layout.addWidget(b)

        btn_p1.clicked.connect(self.proc_win1.show)
        btn_p2.clicked.connect(self.proc_win2.show)
        btn_st.clicked.connect(self.stat_win.show)
        btn_pl.clicked.connect(self.plc_win.show)

        sim_layout = QHBoxLayout()
        self.btn_start = QPushButton("start simulation")
        self.btn_start.setStyleSheet("background-color: #2e7d32; color: white; font-weight: bold; padding: 9px;")
        self.btn_stop = QPushButton("stop simulation")
        self.btn_stop.setStyleSheet("background-color: #c62828; color: white; font-weight: bold; padding: 9px;")

        self.btn_start.clicked.connect(self.start_sim)
        self.btn_stop.clicked.connect(self.stop_sim)
        sim_layout.addWidget(self.btn_start)
        sim_layout.addWidget(self.btn_stop)
        layout.addLayout(sim_layout)

        central.setLayout(layout)
        self.setCentralWidget(central)

        self.timer = QTimer()
        self.timer.timeout.connect(self.process_random_vehicle)

    def start_sim(self):
        self.status_lbl.setText("status: running")
        self.status_lbl.setStyleSheet("background-color: #1b5e20; color: white; padding: 7px; font-weight: bold;")
        self.timer.start(2500)
        self.process_random_vehicle()

    def stop_sim(self):
        self.timer.stop()
        self.status_lbl.setText("status: stopped")
        self.status_lbl.setStyleSheet("background-color: #b71c1c; color: white; padding: 7px; font-weight: bold;")

    def reset_stats(self):
        self.class_stats = {c: [] for c in CLASS_NAMES}
        self.conf_history = []
        self.lane_a_count = 0
        self.lane_b_count = 0
        self.total_revenue = 0
        self.stat_win.update_charts(self.class_stats, self.conf_history)

    def process_random_vehicle(self):
        if self.sample_images:
            self.process_image(random.choice(self.sample_images))

    def process_image(self, img_path):
        pred_class, confidence = predict_vehicle(img_path)
        is_heavy = pred_class in HEAVY_CLASSES
        tariff = 15 if is_heavy else 5

        if is_heavy:
            self.lane_b_count += 1
        else:
            self.lane_a_count += 1

        self.total_revenue += tariff
        self.class_stats[pred_class].append(confidence)
        self.conf_history.append(confidence)

        self.proc_win1.update_view(img_path, pred_class, confidence, is_heavy, tariff)
        self.proc_win2.update_view(self.lane_a_count, self.lane_b_count, is_heavy, self.total_revenue)
        self.stat_win.update_charts(self.class_stats, self.conf_history)
        self.plc_win.update_plc_signals(is_heavy)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())