import pytest
import numpy as np
from app import app, db, BaseStation, Agent, CentralController, build_model, choose_action, compute_reward


def test_build_model_output_shape():
    model = build_model(state_size=2, action_size=3)
    assert model.output_shape == (None, 3)


def test_build_model_input_shape():
    model = build_model(state_size=2, action_size=3)
    assert model.input_shape == (None, 2)


def test_choose_action_exploit():
    model = build_model(state_size=2, action_size=3)
    state = np.array([[0.5, 0.3]])
    action = choose_action(model, state, epsilon=0.0, action_size=3)
    assert action in [0, 1, 2]


def test_choose_action_explore():
    model = build_model(state_size=2, action_size=3)
    state = np.array([[0.5, 0.3]])
    actions = set()
    for _ in range(30):
        a = choose_action(model, state, epsilon=1.0, action_size=3)
        actions.add(a)
    assert len(actions) > 1


def test_compute_reward_optimal():
    reward = compute_reward(power=0.5, traffic=0.5, interference=0.0, energy_cost=0.0)
    assert reward == pytest.approx(1.0)


def test_compute_reward_penalty():
    reward_good = compute_reward(0.5, 0.5, 0.0, 0.0)
    reward_bad = compute_reward(0.9, 0.1, 0.3, 0.2)
    assert reward_good > reward_bad


def test_agent_initialization():
    agent = Agent(station_id=1, state_size=2, action_size=3)
    assert agent.station_id == 1
    assert agent.epsilon == pytest.approx(1.0)
    assert agent.model is not None


def test_agent_act_returns_valid_action():
    agent = Agent(station_id=1, state_size=2, action_size=3)
    state = np.array([0.5, 0.3])
    action = agent.act(state)
    assert action in [0, 1, 2]


def test_agent_epsilon_decay():
    agent = Agent(station_id=1, state_size=2, action_size=3)
    initial_eps = agent.epsilon
    agent.update(state=[0.5, 0.3], action=1, reward=0.5, next_state=[0.6, 0.2])
    assert agent.epsilon <= initial_eps


def test_central_controller_initialization():
    agents = [Agent(station_id=i) for i in range(3)]
    cc = CentralController(agents)
    assert len(cc.agents) == 3


def test_central_controller_step():
    agents = [Agent(station_id=i) for i in range(2)]
    cc = CentralController(agents)
    states = {agent.station_id: np.array([0.5, 0.3]) for agent in cc.agents}
    actions = cc.step(states)
    assert len(actions) == 2
    for action in actions.values():
        assert action in [0, 1, 2]
