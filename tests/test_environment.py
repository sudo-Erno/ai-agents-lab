import json

import numpy as np
import pytest

from src.swarm.agent import Agent
from src.swarm.environment import Environment


def make_agent(agent_id, position, perception_radius=15.0):
    return Agent(
        agent_id=agent_id,
        position=np.array(position, dtype=float),
        velocity=np.zeros(2),
        perception_radius=perception_radius,
        max_speed=1.0,
    )


def test_agent_management_and_missing_ids():
    env = Environment(100, 100)
    agent = make_agent(1, (10, 20))

    env.add_agent(agent)

    assert len(env) == 1
    assert env.get_agent(1) is agent
    assert env.get_agents() == [agent]

    with pytest.raises(ValueError):
        env.add_agent(make_agent(1, (0, 0)))

    with pytest.raises(KeyError):
        env.get_agent(2)

    env.remove_agent(1)
    assert len(env) == 0
    with pytest.raises(KeyError):
        env.remove_agent(1)


@pytest.mark.parametrize(
    ("position", "expected"),
    [((105, 50), (5, 50)), ((-5, 50), (95, 50))],
)
def test_add_agent_normalizes_position(position, expected):
    env = Environment(100, 100)
    agent = make_agent(1, position)

    env.add_agent(agent)

    assert agent.position == pytest.approx(expected)


def test_periodic_displacement_distance_and_neighbors():
    env = Environment(100, 100)
    agent = make_agent(1, (5, 50), perception_radius=15)
    neighbor = make_agent(2, (95, 50), perception_radius=5)
    env.add_agent(agent)
    env.add_agent(neighbor)

    assert env.distance(agent, make_agent(3, (8, 54))) == pytest.approx(5)
    assert env.displacement(agent, neighbor) == pytest.approx((-10, 0))
    assert env.distance(agent, neighbor) == pytest.approx(10)
    assert env.get_neighbors(agent) == [neighbor]

    agent.perception_radius = 5
    assert env.get_neighbors(agent) == []


def test_neighbors_exclude_the_query_agent():
    env = Environment(100, 100)
    agent = make_agent(1, (5, 50))
    env.add_agent(agent)

    assert env.get_neighbors(agent) == []


@pytest.mark.parametrize(
    ("width", "height"),
    [(0, 100), (-1, 100), (float("inf"), 100), (100, float("nan"))],
)
def test_dimensions_must_be_finite_and_positive(width, height):
    with pytest.raises(ValueError):
        Environment(width, height)


def test_get_state_is_json_serializable_and_includes_population():
    env = Environment(100, 100)
    env.add_agent(make_agent(1, (105, 50)))

    state = env.get_state()

    assert state["width"] == 100
    assert state["height"] == 100
    assert state["agents"][0]["position"] == [5.0, 50.0]
    assert json.loads(json.dumps(state)) == state
