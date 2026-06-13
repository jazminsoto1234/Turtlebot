# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Goal

Autonomous visual navigation for a TurtleBot4 robot that follows an unknown circuit reacting to visual cues:
- **Arrows** (left/right/straight) — determine turn direction
- **Traffic lights** — red stops the robot for a configured duration, green continues
- **QR codes** — detect and register up to 3 unique checkpoint codes without human intervention

## Running the Project

```bash
# Activate virtualenv (always required)
source venv/bin/activate.fish   # fish shell
# or
source venv/bin/activate        # bash/zsh

# Receive telemetry (camera + LIDAR) from robot
python recibidor_datos.py

# Keyboard teleop control (Linux only, uses termios)
python control_linux.py

# Main autonomous controller (to be created)
python main.py
```

## Network & Protocol

**Robot:** `192.168.0.103` | Lab WiFi: `Lab_Computech_5G`  
**SSH access (on turtlebot4 network):** `ssh ubuntu@10.42.0.1` — password: `turtlebot4`  
**ROS_DOMAIN_ID:** `4`

Two separate UDP channels:
- **Port 6000** — robot → client: telemetry (SCAN and IMG messages), requires handshake
- **Port 5007** — client → robot: velocity commands as `struct.pack("ff", linear, angular)`

**Handshake protocol** (`recibidor_datos.py`): client sends `HELLO <domain_id> <pairing_code>`, robot replies `ACK <domain_id> <robot_name>`. Constants: `PAIRING_CODE = "ROBOT_A_42"`, `EXPECTED_ROBOT_NAME = "turtlebot4_lite_1"`.

**Telemetry message formats:**
- `SCAN <domain_id> <robot_name> <sec> <nsec> <angle_min> <angle_inc> <n> r1 ... rn`
- `IMG <domain_id> <robot_name> <sec> <nsec> <base64_jpeg>`

## Architecture

```
recibidor_datos.py   ← UDP port 6000 ← Robot (camera + LIDAR)
control_linux.py     → UDP port 5007 → Robot (cmd_vel: linear, angular)
vision.py            ← image frames from recibidor_datos
state_machine.py     ← integrates vision + control decisions
main.py              ← entry point, wires everything together
config.yaml          ← all tunable parameters (HSV thresholds, stop times, speeds)
```

**Constraint:** `recibidor_datos.py` and `control_linux.py` are base components — do not modify their internal structure. Wrap or import them; do not alter function signatures or the UDP protocol.

## Implementation Phases

1. **Vision module (`vision.py`):** HSV segmentation for traffic light color detection; Canny/contour analysis for arrow direction classification using moment asymmetry.
2. **Integration (`main.py`):** Connect image stream from `recibidor_datos` to `vision.py`; feed decisions into a UDP sender (same protocol as `control_linux.py`).
3. **RL fine-tuning:** Stable-Baselines3 (PPO or DQN) for smooth lane centering and curve negotiation.
4. **QR checkpoints:** `pyzbar` or `cv2.QRCodeDetector` to read and deduplicate up to 3 QR codes.

## Config (`config.yaml`)

All constants go here — never hardcode in logic files:
- `traffic_light.red_stop_seconds`
- `traffic_light.hsv_red_lower/upper`, `hsv_green_lower/upper`
- `arrow.min_contour_area`
- `robot.linear_speed`, `robot.angular_speed`
- `robot.ip`, `robot.data_port`, `robot.control_port`

## Environment

- Python 3.14, venv at `venv/`
- Installed: `opencv-python`, `numpy`, `PyQt5`
- Still needed: `stable-baselines3`, `gymnasium`, `pyzbar`, `pyyaml`
- Force X11 backend on Wayland: `os.environ["QT_QPA_PLATFORM"] = "xcb"` (already in `recibidor_datos.py`)

## Robot Setup (one-time)

```bash
ros2 launch turtlebot4_bringup lite.launch.py   # main bringup
ros2 launch turtlebot4_bringup rplidar.launch.py # LIDAR
ros2 launch turtlebot4_bringup oakd.launch.py    # camera
```
