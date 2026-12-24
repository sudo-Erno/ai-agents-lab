import numpy as np

from src.swarm.agent import Agent
from src.swarm.environment import Environment
from src.swarm.simulation import Simulation


def main():
    rng = np.random.default_rng(42)

    environment = Environment(
        width=100.0,
        height=100.0,
    )

    for i in range(100):
        agent = Agent(
            agent_id=i,
            position=rng.uniform(0, 100, size=2),
            velocity=rng.uniform(-1, 1, size=2),
            perception_radius=10.0,
            max_speed=2.0,
        )

        environment.add_agent(agent)

    simulation = Simulation(
        environment=environment,
        dt=0.1,
        record_history=True,
    )

    simulation.run(1000)

    print(f"Steps: {simulation.step_count}")
    print(f"Simulation time: {simulation.time}")
    print(f"Population: {len(environment)}")
    print(f"Snapshots: {len(simulation.get_history())}")


if __name__ == "__main__":
    main()