#!/usr/bin/env python3
import os
import time
import yaml
import threading
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

try:
    from dynamixel_sdk import PortHandler, PacketHandler
    DYNAMIXEL_AVAILABLE = True
except ImportError:
    DYNAMIXEL_AVAILABLE = False

# Configuration and Constants
MOTOR_IDS = {
    "PinkyFlexion":   0,
    "RingFlexion":    1,
    "MiddleFlexion":  2,
    "IndexFlexion":   3,
    "ThumbAdduction": 4,
    "ThumbFlexion":   5,
}
TICKS_PER_REV = 4096
ADDR_TORQUE_ENABLE    = 64
ADDR_PROFILE_VELOCITY = 112
ADDR_GOAL_POSITION    = 116
ADDR_PRESENT_POSITION = 132

DEFAULT_POSES_FILE = "gripper_poses.yaml"

def degrees_to_ticks(degrees):
    return int(degrees * TICKS_PER_REV / 360)

def ticks_to_degrees(ticks):
    return float(ticks * 360 / TICKS_PER_REV)


class HandTroubleshooterGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("DexHand GUI Troubleshooter & Pose Manager")
        self.root.geometry("850x650")
        
        self.ph = None
        self.pkt = None
        self.connected = False
        self.poses = {}
        self.config = {"port": "/dev/ttyACM0", "baud_rate": 2000000, "protocol_version": 2.0, "profile_velocity": 100}
        
        self.load_poses_file(DEFAULT_POSES_FILE)
        self.build_ui()
        
    def load_poses_file(self, filepath):
        if os.path.exists(filepath):
            try:
                with open(filepath, "r") as f:
                    data = yaml.safe_load(f) or {}
                    self.config.update(data.get("config", {}))
                    self.poses = data.get("poses", {})
            except Exception as e:
                print(f"Error loading YAML: {e}")

    def save_poses_file(self, filepath):
        data = {"config": self.config, "poses": self.poses}
        try:
            with open(filepath, "w") as f:
                yaml.safe_dump(data, f, default_flow_style=False)
            return True
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save file: {e}")
            return False

    def build_ui(self):
        # 1. Connection Panel
        conn_frame = ttk.LabelFrame(self.root, text=" Hardware Connection ")
        conn_frame.pack(fill="x", padx=10, pady=5)
        
        ttk.Label(conn_frame, text="Port:").grid(row=0, column=0, padx=5, pady=5)
        self.port_entry = ttk.Entry(conn_frame, width=15)
        self.port_entry.insert(0, self.config["port"])
        self.port_entry.grid(row=0, column=1, padx=5, pady=5)
        
        ttk.Label(conn_frame, text="Baud:").grid(row=0, column=2, padx=5, pady=5)
        self.baud_entry = ttk.Entry(conn_frame, width=10)
        self.baud_entry.insert(0, str(self.config["baud_rate"]))
        self.baud_entry.grid(row=0, column=3, padx=5, pady=5)
        
        self.conn_btn = ttk.Button(conn_frame, text="Connect Hand", command=self.toggle_connection)
        self.conn_btn.grid(row=0, column=4, padx=15, pady=5)
        
        self.status_lbl = ttk.Label(conn_frame, text="Disconnected", foreground="red", font=('Helvetica', 10, 'bold'))
        self.status_lbl.grid(row=0, column=5, padx=5, pady=5)

        # Main Workspace Split
        main_pane = ttk.PanedWindow(self.root, orient="horizontal")
        main_pane.pack(fill="both", expand=True, padx=10, pady=5)

        # Left Column: Manual Control Sliders
        slider_frame = ttk.LabelFrame(main_pane, text=" Individual Motor Controls (Degrees) ")
        main_pane.add(slider_frame, weight=3)
        
        self.sliders = {}
        self.deg_labels = {}
        
        for idx, (name, motor_id) in enumerate(sorted(MOTOR_IDS.items(), key=lambda x: x[1])):
            ttk.Label(slider_frame, text=f"{name} (ID: {motor_id})").grid(row=idx, column=0, sticky="w", padx=10, pady=10)
            
            slider = ttk.Scale(slider_frame, from_=0, to=360, orient="horizontal", length=250)
            slider.set(0)
            slider.grid(row=idx, column=1, padx=5, pady=10)
            # Bind slider release to update hardware position instantly if connected
            slider.bind("<ButtonRelease-1>", lambda event, n=name: self.on_slider_moved(n))
            self.sliders[name] = slider
            
            lbl = ttk.Label(slider_frame, text="0.0°")
            lbl.grid(row=idx, column=2, padx=5, pady=10)
            self.deg_labels[name] = lbl

        # Right Column: Pose Management & Replay
        right_frame = ttk.Frame(main_pane)
        main_pane.add(right_frame, weight=2)
        
        pose_mgmt_frame = ttk.LabelFrame(right_frame, text=" Saved Poses ")
        pose_mgmt_frame.pack(fill="both", expand=True, pady=(0, 5))
        
        self.pose_listbox = tk.Listbox(pose_mgmt_frame, selectmode="single")
        self.pose_listbox.pack(fill="both", expand=True, padx=5, pady=5)
        self.update_pose_listbox()
        
        # Pose Operation Buttons
        btn_grid = ttk.Frame(pose_mgmt_frame)
        btn_grid.pack(fill="x", padx=5, pady=5)
        
        ttk.Label(btn_grid, text="Name:").grid(row=0, column=0, padx=2, pady=2)
        self.pose_name_entry = ttk.Entry(btn_grid, width=12)
        self.pose_name_entry.grid(row=0, column=1, padx=2, pady=2)
        
        ttk.Button(btn_grid, text="Capture Current", command=self.capture_pose).grid(row=0, column=2, padx=2, pady=2)
        ttk.Button(btn_grid, text="Delete Selected", command=self.delete_pose).grid(row=0, column=3, padx=2, pady=2)
        
        ttk.Button(btn_grid, text="Load To Sliders", command=self.load_selected_to_sliders).grid(row=1, column=0, columnspan=2, sticky="ew", padx=2, pady=2)
        ttk.Button(btn_grid, text="Send Selected", command=self.send_selected_to_hand).grid(row=1, column=2, columnspan=2, sticky="ew", padx=2, pady=2)
        
        # Replay Sequence Frame
        replay_frame = ttk.LabelFrame(right_frame, text=" Sequence Replay (Playback) ")
        replay_frame.pack(fill="x", pady=5)
        
        ttk.Label(replay_frame, text="Delay between poses (sec):").pack(side="left", padx=5, pady=5)
        self.delay_spin = ttk.Spinbox(replay_frame, from_=0.1, to=10.0, increment=0.1, width=5)
        self.delay_spin.set(1.0)
        self.delay_spin.pack(side="left", padx=5, pady=5)
        
        ttk.Button(replay_frame, text="Replay All Poses", command=self.start_replay_thread).pack(side="right", padx=5, pady=5)

    def toggle_connection(self):
        if self.connected:
            self.disconnect_hardware()
        else:
            self.connect_hardware()

    def connect_hardware(self):
        if not DYNAMIXEL_AVAILABLE:
            messagebox.showerror("Dependency Error", "dynamixel_sdk is not installed or available.")
            return
            
        port = self.port_entry.get()
        try:
            baud = int(self.baud_entry.get())
        except ValueError:
            messagebox.showerror("Input Error", "Baud rate must be an integer.")
            return
            
        self.ph = PortHandler(port)
        self.pkt = PacketHandler(self.config["protocol_version"])
        
        if not self.ph.openPort():
            messagebox.showerror("Connection Error", f"Failed to open port {port}")
            return
        if not self.ph.setBaudRate(baud):
            messagebox.showerror("Connection Error", "Failed to set baud rate")
            return
            
        # Enable Torque and Profile Velocity
        for dxl_id in MOTOR_IDS.values():
            self.pkt.write1ByteTxRx(self.ph, dxl_id, ADDR_TORQUE_ENABLE, 1)
            self.pkt.write4ByteTxRx(self.ph, dxl_id, ADDR_PROFILE_VELOCITY, self.config["profile_velocity"])
            
        self.connected = True
        self.config["port"] = port
        self.config["baud_rate"] = baud
        self.status_lbl.config(text="Connected", foreground="green")
        self.conn_btn.config(text="Disconnect")
        self.read_live_positions()

    def disconnect_hardware(self):
        if self.ph:
            for dxl_id in MOTOR_IDS.values():
                self.pkt.write1ByteTxRx(self.ph, dxl_id, ADDR_TORQUE_ENABLE, 0)
            self.ph.closePort()
        self.connected = False
        self.status_lbl.config(text="Disconnected", foreground="red")
        self.conn_btn.config(text="Connect Hand")

    def read_live_positions(self):
        if not self.connected: return
        for name, dxl_id in MOTOR_IDS.items():
            present, _, _ = self.pkt.read4ByteTxRx(self.ph, dxl_id, ADDR_PRESENT_POSITION)
            # handle two's-complement rollover
            ticks = present - 0x100000000 if present & 0x80000000 else present
            deg = ticks_to_degrees(ticks)
            if 0 <= deg <= 360:
                self.sliders[name].set(deg)
                self.deg_labels[name].config(text=f"{deg:.1f}°")

    def on_slider_moved(self, name):
        deg = self.sliders[name].get()
        self.deg_labels[name].config(text=f"{deg:.1f}°")
        if self.connected:
            ticks = degrees_to_ticks(deg)
            dxl_id = MOTOR_IDS[name]
            self.pkt.write4ByteTxRx(self.ph, dxl_id, ADDR_GOAL_POSITION, ticks & 0xFFFFFFFF)

    def update_pose_listbox(self):
        self.pose_listbox.delete(0, tk.END)
        for pose_name in self.poses.keys():
            self.pose_listbox.insert(tk.END, pose_name)

    def capture_pose(self):
        name = self.pose_name_entry.get().strip()
        if not name:
            messagebox.showwarning("Warning", "Please provide a name for the pose.")
            return
            
        motor_degrees = {}
        for motor_name, slider in self.sliders.items():
            motor_degrees[motor_name] = round(slider.get(), 2)
            
        self.poses[name] = {"motor_degrees": motor_degrees}
        self.update_pose_listbox()
        self.save_poses_file(DEFAULT_POSES_FILE)

    def delete_pose(self):
        selection = self.pose_listbox.curselection()
        if not selection: return
        pose_name = self.pose_listbox.get(selection[0])
        del self.poses[pose_name]
        self.update_pose_listbox()
        self.save_poses_file(DEFAULT_POSES_FILE)

    def load_selected_to_sliders(self):
        selection = self.pose_listbox.curselection()
        if not selection: return
        pose_name = self.pose_listbox.get(selection[0])
        pose_data = self.poses[pose_name].get("motor_degrees", {})
        
        for name, deg in pose_data.items():
            if name in self.sliders:
                self.sliders[name].set(deg)
                self.deg_labels[name].config(text=f"{deg:.1f}°")

    def send_selected_to_hand(self):
        self.load_selected_to_sliders()
        if not self.connected:
            messagebox.showwarning("Simulation Mode", "Hand not connected. Sliders updated visually.")
            return
        for name, slider in self.sliders.items():
            ticks = degrees_to_ticks(slider.get())
            self.pkt.write4ByteTxRx(self.ph, MOTOR_IDS[name], ADDR_GOAL_POSITION, ticks & 0xFFFFFFFF)

    def start_replay_thread(self):
        if not self.poses:
            messagebox.showwarning("Warning", "No poses saved to replay.")
            return
        threading.Thread(target=self.replay_sequence, daemon=True).start()

    def replay_sequence(self):
        try:
            delay = float(self.delay_spin.get())
        except ValueError:
            delay = 1.0
            
        for pose_name in self.poses.keys():
            print(f"Replaying pose: {pose_name}")
            pose_data = self.poses[pose_name].get("motor_degrees", {})
            
            # Send values over UI & Hardware
            for name, deg in pose_data.items():
                self.sliders[name].set(deg)
                self.deg_labels[name].config(text=f"{deg:.1f}°")
                if self.connected:
                    ticks = degrees_to_ticks(deg)
                    self.pkt.write4ByteTxRx(self.ph, MOTOR_IDS[name], ADDR_GOAL_POSITION, ticks & 0xFFFFFFFF)
            time.sleep(delay)


if __name__ == "__main__":
    root = tk.Tk()
    app = HandTroubleshooterGUI(root)
    root.mainloop()