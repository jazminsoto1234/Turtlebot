"""
Observation building, action definitions, and reward computation for the RL agent.

This module is intentionally NOT a full gymnasium.Env subclass — the robot runs
in real-time and we manage the RL loop manually in rl_agent.py.
"""
import numpy as np
import cv2
from enum import IntEnum

import gymnasium as gym
from gymnasium import spaces

from vision import TrafficState, ArrowDir
from obstacle import ObstacleReport


# ── Action space ──────────────────────────────────────────────────────────────

class RLAction(IntEnum):
    FORWARD       = 0
    GENTLE_LEFT   = 1
    GENTLE_RIGHT  = 2
    SHARP_LEFT    = 3
    SHARP_RIGHT   = 4

    @property
    def label(self) -> str:
        return self.name


def action_to_vel(action: "RLAction", cfg: dict) -> tuple[float, float]:
    """Returns (linear m/s, angular rad/s) for the given action."""
    v, w = cfg["movement"]["rl_actions"][int(action)]
    return float(v), float(w)


# ── Observation ───────────────────────────────────────────────────────────────

def obs_space(img_size: int) -> spaces.Dict:
    return spaces.Dict({
        "image":   spaces.Box(0, 255, (img_size, img_size, 3), dtype=np.uint8),
        "lidar":   spaces.Box(0.0, 1.0, (3,),  dtype=np.float32),
        "traffic": spaces.Box(0.0, 1.0, (3,),  dtype=np.float32),
        "arrow":   spaces.Box(0.0, 1.0, (4,),  dtype=np.float32),
    })


def act_space() -> spaces.Discrete:
    return spaces.Discrete(len(RLAction))


_TRAFFIC_IDX = {TrafficState.RED: 0, TrafficState.GREEN: 1, TrafficState.UNKNOWN: 2}
_ARROW_IDX   = {ArrowDir.LEFT: 0, ArrowDir.RIGHT: 1,
                ArrowDir.STRAIGHT: 2, ArrowDir.UNKNOWN: 3}


def build_obs(frame: np.ndarray, obs_report: ObstacleReport,
              traffic: TrafficState, arrow: ArrowDir,
              img_size: int) -> dict:
    img = cv2.resize(frame, (img_size, img_size))

    # Normalización LIDAR. None (sin lectura confiable) se trata distinto según
    # el sector: el frente es crítico para choques, así que ante la duda se le
    # reporta al agente como "cerca" (0.0). Los laterales, menos críticos, se
    # tratan como "libre" (max_d) para no inducir giros nerviosos sin motivo.
    max_d = 2.0
    front = obs_report.front_dist
    lidar = np.array([
        (min(front, max_d) / max_d) if front is not None else 0.0,
        min(obs_report.left_dist  or max_d, max_d) / max_d,
        min(obs_report.right_dist or max_d, max_d) / max_d,
    ], dtype=np.float32)

    traffic_oh = np.zeros(3, dtype=np.float32)
    traffic_oh[_TRAFFIC_IDX[traffic]] = 1.0

    arrow_oh = np.zeros(4, dtype=np.float32)
    arrow_oh[_ARROW_IDX[arrow]] = 1.0

    return {"image": img, "lidar": lidar, "traffic": traffic_oh, "arrow": arrow_oh}


# ── Reward ────────────────────────────────────────────────────────────────────

def compute_reward(action: RLAction,
                   obs_report: ObstacleReport,
                   traffic: TrafficState,
                   arrow: ArrowDir,
                   new_checkpoint: bool,
                   cfg: dict) -> tuple[float, bool]:
    """
    Returns (reward, done).
    done=True signals a "virtual episode end" (collision or timeout — handled
    by the caller). The robot keeps running physically; no teleport happens.
    """
    r   = cfg["rl"]["reward"]
    obs = cfg["obstacle"]
    reward = 0.0
    done   = False

    # ── Forward progress ──────────────────────────────────────────────────────
    if action in (RLAction.FORWARD, RLAction.GENTLE_LEFT, RLAction.GENTLE_RIGHT):
        reward += r["forward_step"]
    else:
        # Penalizar giro en seco (sin avanzar) para evitar que el robot se quede girando
        reward -= r["spin_penalty"]

    # ── Proximidad al obstáculo (proporcional a qué tan cerca está) ───────────
    front_d    = obs_report.front_dist or 2.0
    safe_dist  = obs["front_min_dist"]
    if front_d < safe_dist:
        ratio   = (safe_dist - front_d) / safe_dist   # 0→1 cuanto más cerca
        reward -= r["proximity_penalty"] * ratio

    # ── Colisión: distancia crítica → episodio termina ────────────────────────
    collision_threshold = safe_dist * 0.45
    if obs_report.front_dist is not None and obs_report.front_dist < collision_threshold:
        reward -= r["collision_penalty"]
        done    = True

    # ── Seguimiento de flechas ────────────────────────────────────────────────
    if arrow != ArrowDir.UNKNOWN:
        correct = (
            (arrow == ArrowDir.LEFT    and action == RLAction.SHARP_LEFT)   or
            (arrow == ArrowDir.RIGHT   and action == RLAction.SHARP_RIGHT)  or
            (arrow == ArrowDir.STRAIGHT and action == RLAction.FORWARD)
        )
        reward += r["arrow_reward"] if correct else -r["arrow_penalty"]

    # ── Semáforo ──────────────────────────────────────────────────────────────
    if traffic == TrafficState.RED:
        if action in (RLAction.FORWARD, RLAction.GENTLE_LEFT, RLAction.GENTLE_RIGHT):
            reward -= r["red_light_penalty"]

    # ── Checkpoint QR ─────────────────────────────────────────────────────────
    if new_checkpoint:
        reward += r["checkpoint_reward"]

    return reward, done


# ── Conversión de formato de observación ─────────────────────────────────────
#
# SB3's DictReplayBuffer guarda imágenes en formato channel-first con dim de batch:
#   predict()           espera  {"image": (H, W, C),   "lidar": (D,), ...}
#   replay_buffer.add() espera  {"image": (1, C, H, W), "lidar": (1, D), ...}
#
# La función to_buffer_obs() convierte entre ambos formatos.

def to_buffer_obs(obs: dict) -> dict:
    """Convierte obs de formato predict a formato replay buffer (SB3)."""
    result = {}
    for k, v in obs.items():
        if k == "image" and v.ndim == 3:          # (H, W, C) → (1, C, H, W)
            result[k] = v.transpose(2, 0, 1)[np.newaxis]
        else:                                      # (D,) → (1, D)
            result[k] = v[np.newaxis]
    return result


# ── Dummy env (solo para inicializar DQN en SB3) ──────────────────────────────

class _DummyEnv(gym.Env):
    """Nunca se ejecuta realmente — solo para que SB3 infiera los espacios."""
    def __init__(self, img_size: int):
        self.observation_space = obs_space(img_size)
        self.action_space      = act_space()

    def reset(self, **kwargs):
        return self.observation_space.sample(), {}

    def step(self, action):
        return self.observation_space.sample(), 0.0, False, False, {}
