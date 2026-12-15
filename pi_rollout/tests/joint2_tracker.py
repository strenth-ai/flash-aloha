#!/usr/bin/env python3
"""Live joint 2 current and faults. Run: python3 joint2_tracker.py --can can4

Requires piper_sdk and tkinter. Listens without enabling motors or sending targets.
Logs current and cached driver flags to CSV; no current safety threshold is assumed.
"""

import argparse
from collections import deque
import csv
from datetime import datetime
from pathlib import Path
import time
import tkinter as tk


class CurrentGraph:
    def __init__(self, root, piper, log_file):
        self.root = root
        self.piper = piper
        self.log_file = log_file
        self.writer = csv.writer(log_file)
        self.writer.writerow(("elapsed_s", "sampled_at_unix", "current_A", "current_feedback_stamp",
                              "status_feedback_stamp", "collision", "overcurrent", "driver_error"))
        self.started = time.monotonic()
        self.last_flush = self.started
        self.samples = deque(maxlen=2000)
        self.events = deque(maxlen=2000)
        self.last_stamp = 0
        self.previous_flags = None
        self.peak = 0.0
        self.window_seconds = 15

        root.title("PiperX - Joint 2 tracker")
        root.geometry("1000x520")
        self.readout = tk.Label(root, text="Waiting for joint 2 feedback...", font=("Arial", 16))
        self.readout.pack(pady=10)
        self.flags = tk.Label(root, text="Waiting for driver flags...", font=("Arial", 13))
        self.flags.pack()
        self.last_event = tk.Label(root, text="No fault observed yet", font=("Arial", 11))
        self.last_event.pack(pady=5)
        self.canvas = tk.Canvas(root, bg="white", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        tk.Label(root, text="15 seconds | Up to 50 Hz | Red markers: fault first observed | "
                            "Current and flags arrive separately").pack(pady=5)
        tk.Label(root, text=f"CSV: {log_file.name}", wraplength=950).pack(pady=5)
        self.update()

    def update(self):
        now = time.monotonic()
        wall_time = time.time()
        feedback = self.piper.GetArmHighSpdInfoMsgs()
        stamp = feedback.time_stamp
        motor = feedback.motor_2
        current_A = None
        if stamp > 0 and wall_time - stamp <= 1 and motor.can_id == 0x252:
            current_A = motor.current * 0.001
            if stamp != self.last_stamp:
                self.samples.append((now, current_A))
                self.last_stamp = stamp
                self.peak = max(self.peak, abs(current_A))
            self.readout.config(
                text=f"J2: {current_A:.3f} A     Peak |I| since start: {self.peak:.3f} A",
                fg="black",
            )
        else:
            self.readout.config(text="Current feedback missing or stale", fg="red")

        low = self.piper.GetArmLowSpdInfoMsgs()
        low_stamp = low.time_stamp
        driver = low.motor_2
        flags = None
        if low_stamp > 0 and wall_time - low_stamp <= 1 and driver.can_id == 0x262:
            # Copy the bits together; the SDK also exposes a mutable foc_status object.
            code = driver.foc_status_code
            flags = tuple(bool(code & (1 << bit)) for bit in (4, 2, 5))
            names = ("Collision", "Overcurrent", "Driver error")
            self.flags.config(text="    ".join(f"{name}: {int(value)}"
                                               for name, value in zip(names, flags)),
                              fg="red" if any(flags) else "darkgreen")
            newly_active = [name for index, name in enumerate(names)
                            if flags[index] and (self.previous_flags is None
                                                  or not self.previous_flags[index])]
            if newly_active:
                label = ", ".join(newly_active)
                self.events.append((now, label))
                current_text = "unknown" if current_A is None else f"{current_A:.3f} A"
                self.last_event.config(
                    text=f"Last fault observed at {now - self.started:.2f} s: {label} | "
                         f"Latest current: {current_text} | Peak |I| so far: {self.peak:.3f} A",
                    fg="red",
                )
            self.previous_flags = flags
        else:
            self.flags.config(text="Driver flags unknown - feedback missing or stale", fg="red")
            self.previous_flags = None

        csv_flags = ("", "", "") if flags is None else tuple(int(flag) for flag in flags)
        self.writer.writerow((f"{now - self.started:.6f}", f"{wall_time:.6f}",
                              "" if current_A is None else f"{current_A:.6f}",
                              stamp, low_stamp, *csv_flags))
        if now - self.last_flush >= 1 or (flags is not None and any(flags)):
            self.log_file.flush()
            self.last_flush = now

        while self.samples and self.samples[0][0] < now - self.window_seconds:
            self.samples.popleft()
        while self.events and self.events[0][0] < now - self.window_seconds:
            self.events.popleft()
        self.draw(now)
        self.root.after(20, self.update)

    def draw(self, now):
        canvas = self.canvas
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 150 or height < 100:
            return
        left, right, top, bottom = 65, width - 20, 25, height - 45
        maximum = max(1.0, max((abs(value) for _, value in self.samples), default=0) * 1.15)

        canvas.create_text(15, top, text="A", anchor="w")
        for index in range(5):
            value = maximum * (index / 2 - 1)
            y = bottom - (bottom - top) * index / 4
            canvas.create_line(left, y, right, y, fill="#dddddd")
            canvas.create_text(left - 8, y, text=f"{value:.2f}", anchor="e")
        canvas.create_line(left, (top + bottom) / 2, right, (top + bottom) / 2, fill="#888888")
        for seconds_ago in (15, 10, 5, 0):
            x = right - (right - left) * seconds_ago / self.window_seconds
            canvas.create_line(x, top, x, bottom, fill="#eeeeee")
            canvas.create_text(x, bottom + 15, text=str(-seconds_ago))
        canvas.create_text((left + right) / 2, height - 8, text="Time relative to now (s)")

        # shortcut: 20 ms polling can miss shorter spikes; use raw CAN capture if needed.
        # SDK timestamps cover all six motors, so freshness is not a per-joint heartbeat.
        points = []
        for timestamp, value in self.samples:
            x = right - (now - timestamp) / self.window_seconds * (right - left)
            y = bottom - (value + maximum) / (2 * maximum) * (bottom - top)
            # Leave a gap if feedback was interrupted.
            if points and timestamp - previous_time > 0.5:
                if len(points) >= 4:
                    canvas.create_line(*points, fill="#1769aa", width=2)
                points = []
            points.extend((x, y))
            previous_time = timestamp
        if len(points) >= 4:
            canvas.create_line(*points, fill="#1769aa", width=2)
        for timestamp, label in self.events:
            x = right - (now - timestamp) / self.window_seconds * (right - left)
            canvas.create_line(x, top, x, bottom, fill="red", dash=(4, 3))
            canvas.create_text(x - 3, top + 5, text=label, fill="red", anchor="ne")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--can", default="can4", help="CAN interface (default: can4)")
    parser.add_argument("--csv", type=Path, help="CSV output path (default: outputs/joint2_tracker/)")
    args = parser.parse_args(argv)
    log_path = args.csv or (Path(__file__).resolve().parents[2] / "outputs" / "joint2_tracker"
                            / f"joint2_{datetime.now():%Y%m%d_%H%M%S_%f}.csv")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    from piper_sdk import C_PiperInterface_V3

    root = tk.Tk()
    piper = C_PiperInterface_V3(can_name=args.can)
    try:
        with log_path.open("x", newline="") as log_file:
            piper.ConnectPort(piper_init=False)
            print(f"Saving joint 2 current and driver flags to {log_path}", flush=True)
            CurrentGraph(root, piper, log_file)
            root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        piper.DisconnectPort(thread_timeout=1.0)


if __name__ == "__main__":
    main()
