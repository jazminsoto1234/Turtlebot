"""
Obstacle detection from LIDAR LaserScan data.

Coordinate convention (ROS REP-103):
  - angle 0    → frente del robot
  - angle +π/2 → izquierda
  - angle -π/2 → derecha
"""
import math
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional


class ObstacleZone(Enum):
    CLEAR        = auto()
    FRONT        = auto()       # frena completamente → backup + giro
    FRONT_LEFT   = auto()       # frena → backup + giro derecha
    FRONT_RIGHT  = auto()       # frena → backup + giro izquierda
    SIDE_LEFT    = auto()       # corrección suave a la derecha, sin frenar
    SIDE_RIGHT   = auto()       # corrección suave a la izquierda, sin frenar


@dataclass
class ScanData:
    angle_min: float
    angle_inc: float
    ranges: list[float]

    def angle_at(self, idx: int) -> float:
        return self.angle_min + idx * self.angle_inc

    def sector_min_reliable(self, center_deg: float, half_width_deg: float,
                            min_readings: int, min_range: float) -> Optional[float]:
        """
        Distancia mínima válida en el sector [center ± half_width].
        Filtra lecturas menores a min_range (reflecciones propias del robot).
        Exige al menos min_readings lecturas válidas antes de confiar en el resultado.
        """
        center = math.radians(center_deg)
        half   = math.radians(half_width_deg)
        lo = center - half
        hi = center + half

        valid = []
        for i, r in enumerate(self.ranges):
            if math.isfinite(r) and min_range < r:
                a = math.atan2(math.sin(self.angle_at(i)),
                               math.cos(self.angle_at(i)))
                if lo <= a <= hi:
                    valid.append(r)

        if len(valid) < min_readings:
            return None
        return min(valid)


@dataclass
class ObstacleReport:
    zone: ObstacleZone   = ObstacleZone.CLEAR
    front_dist: Optional[float] = None
    left_dist:  Optional[float] = None
    right_dist: Optional[float] = None

    @property
    def is_front(self) -> bool:
        """Obstáculo al frente — requiere stop + backup + giro."""
        return self.zone in (ObstacleZone.FRONT,
                             ObstacleZone.FRONT_LEFT,
                             ObstacleZone.FRONT_RIGHT)

    @property
    def is_side_only(self) -> bool:
        """Solo obstáculo lateral — corrección suave sin frenar."""
        return self.zone in (ObstacleZone.SIDE_LEFT, ObstacleZone.SIDE_RIGHT)

    @property
    def is_clear(self) -> bool:
        return self.zone == ObstacleZone.CLEAR


class ObstacleDetector:
    def __init__(self, cfg: dict):
        obs = cfg["obstacle"]
        self._front_min  = obs["front_min_dist"]
        self._side_min   = obs["side_min_dist"]
        self._front_cone = obs["front_cone_deg"]
        self._side_cone  = obs["side_cone_deg"]
        self._min_range  = obs["min_range"]
        self._min_valid  = obs["min_valid_readings"]

    def front_distance(self, scan: ScanData) -> Optional[float]:
        """Distancia mínima confiable en el cono frontal. Usada por la capa de
        seguridad para clampar la velocidad sin re-analizar todos los sectores."""
        return scan.sector_min_reliable(
            0, self._front_cone, self._min_valid, self._min_range)

    def analyze(self, scan: ScanData) -> ObstacleReport:
        report = ObstacleReport()

        report.front_dist = scan.sector_min_reliable(
            0,   self._front_cone, self._min_valid, self._min_range)
        report.left_dist  = scan.sector_min_reliable(
            90,  self._side_cone,  self._min_valid, self._min_range)
        report.right_dist = scan.sector_min_reliable(
            -90, self._side_cone,  self._min_valid, self._min_range)

        front_blocked = (report.front_dist is not None
                         and report.front_dist < self._front_min)
        left_blocked  = (report.left_dist  is not None
                         and report.left_dist  < self._side_min)
        right_blocked = (report.right_dist is not None
                         and report.right_dist < self._side_min)

        if front_blocked and left_blocked:
            report.zone = ObstacleZone.FRONT_LEFT
        elif front_blocked and right_blocked:
            report.zone = ObstacleZone.FRONT_RIGHT
        elif front_blocked:
            l = report.left_dist  or float("inf")
            r = report.right_dist or float("inf")
            # Girar hacia el lado con más espacio libre
            report.zone = (ObstacleZone.FRONT_RIGHT if l <= r
                           else ObstacleZone.FRONT_LEFT)
        elif left_blocked:
            report.zone = ObstacleZone.SIDE_LEFT
        elif right_blocked:
            report.zone = ObstacleZone.SIDE_RIGHT
        else:
            report.zone = ObstacleZone.CLEAR

        return report
