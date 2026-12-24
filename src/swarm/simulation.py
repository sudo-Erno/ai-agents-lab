from .environment import Environment


class Simulation:

    def __init__(
        self,
        environment: Environment,
        dt: float = 1.0,
        record_history: bool = False,
    ):
        ...

    def step(self) -> None:
        ...

    def run(self, steps: int) -> None:
        ...

    def get_state(self) -> dict:
        ...

    def get_history(self) -> list[dict]:
        ...

    def reset(self) -> None:
        ...

    @property
    def time(self) -> float:
        ...

    @property
    def step_count(self) -> int:
        ...