
import numpy as np

from .agent import Agent


class Environment:

    def __init__(
        self,
        width: float,
        height: float,
    ):
        try:
            dimensions = np.asarray(
                [width, height],
                dtype=np.float64,
            )
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(
                "Environment dimensions must be finite and positive"
            ) from error

        if dimensions.shape != (2,):
            raise ValueError(
                "Environment dimensions must be scalar values"
            )

        if (
            not np.all(np.isfinite(dimensions))
            or np.any(dimensions <= 0)
        ):
            raise ValueError(
                "Environment dimensions must be finite and positive"
            )

        self._dimensions = dimensions
        self._dimensions.setflags(write=False)

        self._half_dimensions = self._dimensions / 2
        self._half_dimensions.setflags(write=False)

        self._agents: dict[int, Agent] = {}

    @property
    def width(self) -> float:
        return float(self._dimensions[0])

    @property
    def height(self) -> float:
        return float(self._dimensions[1])

    def add_agent(self, agent: Agent) -> None:
        if agent.agent_id in self._agents:
            raise ValueError(
                f"Agent ID {agent.agent_id} is already registered"
            )

        self.apply_boundary(agent)
        self._agents[agent.agent_id] = agent

    def remove_agent(self, agent_id: int) -> None:
        del self._agents[agent_id]

    def get_agent(self, agent_id: int) -> Agent:
        return self._agents[agent_id]

    def get_agents(self) -> list[Agent]:
        return list(self._agents.values())

    def apply_boundary(self, agent: Agent) -> None:
        agent.position %= self._dimensions

    def displacement(
        self,
        agent: Agent,
        other: Agent,
    ) -> np.ndarray:
        """
        Compute the minimum-image displacement from agent to other
        under periodic boundary conditions.

        Each component belongs to [-L/2, L/2).
        At exactly half the domain size, the negative direction
        is selected.
        """
        delta = other.position - agent.position

        return (
            (delta + self._half_dimensions) % self._dimensions
            - self._half_dimensions
        )

    def distance(
        self,
        agent: Agent,
        other: Agent,
    ) -> float:
        return float(
            np.linalg.norm(
                self.displacement(agent, other)
            )
        )

    def get_neighbors(self, agent: Agent) -> list[Agent]:
        radius_squared = agent.perception_radius**2
        neighbors: list[Agent] = []

        for other in self._agents.values():
            if other.agent_id == agent.agent_id:
                continue

            delta = self.displacement(agent, other)
            distance_squared = np.dot(delta, delta)

            if distance_squared <= radius_squared:
                neighbors.append(other)

        return neighbors

    def get_state(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "agents": [
                agent.get_state()
                for agent in self._agents.values()
            ],
        }

    def __len__(self) -> int:
        return len(self._agents)
