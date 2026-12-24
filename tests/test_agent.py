import json

import numpy as np
import pytest

from src.swarm.agent import Agent


def make_agent(position, velocity=(0.0, 0.0), **kwargs):
    return Agent(
        agent_id=kwargs.get("agent_id", 1),
        position=np.array(position, dtype=float),
        velocity=np.array(velocity, dtype=float),
        perception_radius=kwargs.get("perception_radius", 5.0),
        max_speed=kwargs.get("max_speed", 2.0),
    )


def test_get_state_returns_json_serializable_parameters_as_lists():
    agent = make_agent((1, 2), (3, 4))

    state = agent.get_state()

    assert state == {
        "agent_id": 1,
        "position": [1.0, 2.0],
        "velocity": [3.0, 4.0],
        "perception_radius": 5.0,
        "max_speed": 2.0,
    }
    assert json.loads(json.dumps(state)) == state


def test_distance_and_perception_use_euclidean_distance():
    agent = make_agent((0, 0), perception_radius=5.0)
    other = make_agent((3, 4), agent_id=2)

    assert agent.distance_to(other) == pytest.approx(5.0)
    assert agent.can_perceive(other)
    assert not make_agent((0, 0), perception_radius=4.9).can_perceive(other)


def test_limit_velocity_caps_speed_without_changing_submaximal_velocity():
    agent = make_agent((0, 0), (3, 4), max_speed=2.0)

    agent.limit_velocity()

    assert np.linalg.norm(agent.velocity) == pytest.approx(2.0)
    assert agent.velocity == pytest.approx([1.2, 1.6])

    slower_agent = make_agent((0, 0), (1, 1), max_speed=2.0)
    original_velocity = slower_agent.velocity.copy()
    slower_agent.limit_velocity()
    assert slower_agent.velocity == pytest.approx(original_velocity)
