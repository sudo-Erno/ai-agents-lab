
import numpy as np


class Agent:

    def __init__(
        self,
        agent_id: int,
        position: np.ndarray,
        velocity: np.ndarray,
        perception_radius: float,
        max_speed: float,
    ):
        self.agent_id = int(agent_id)

        self.position = np.array(
            position, dtype=np.float64, copy=True
        )

        self.velocity = np.array(
            velocity, dtype=np.float64, copy=True
        )

        self.perception_radius = float(perception_radius)
        self.max_speed = float(max_speed)

        self._validate()

    def _validate(self) -> None:
        if self.position.shape != (2,):
            raise ValueError("Position must be a 2D vector")

        if self.velocity.shape != (2,):
            raise ValueError("Velocity must be a 2D vector")

        if not np.all(np.isfinite(self.position)):
            raise ValueError("Position must contain finite values")

        if not np.all(np.isfinite(self.velocity)):
            raise ValueError("Velocity must contain finite values")

        if not np.isfinite(self.perception_radius) or self.perception_radius < 0:
            raise ValueError("Perception radius must be finite and non-negative")

        if not np.isfinite(self.max_speed) or self.max_speed < 0:
            raise ValueError("Max speed must be finite and non-negative")

    def move(self, dt: float = 1.0) -> None:
        self.position += self.velocity * dt

    def distance_to(self, other: "Agent") -> float:
        return float(
            np.linalg.norm(self.position - other.position)
        )

    def can_perceive(self, other: "Agent") -> bool:
        if self.agent_id == other.agent_id:
            return False

        delta = self.position - other.position
        distance_squared = np.dot(delta, delta)

        return bool(
            distance_squared <= self.perception_radius**2
        )

    def limit_velocity(self) -> None:
        speed_squared = np.dot(self.velocity, self.velocity)
        max_speed_squared = self.max_speed**2

        if speed_squared > max_speed_squared:
            self.velocity *= (
                self.max_speed / np.sqrt(speed_squared)
            )

    def get_state(self) -> dict[str, int | float | list[float]]:
        return {
            "agent_id": self.agent_id,
            "position": self.position.tolist(),
            "velocity": self.velocity.tolist(),
            "perception_radius": self.perception_radius,
            "max_speed": self.max_speed,
        }
