"""
TDD — Фаза 2a: Тести для MobileNetworkEnv
"""
import pytest
import numpy as np
from app import MobileNetworkEnv


def test_env_reset_returns_valid_state():
    """reset() повертає стан з 2 елементів у діапазоні [0, 1]"""
    env = MobileNetworkEnv()
    state = env.reset()
    assert len(state) == 2
    assert all(0.0 <= s <= 1.0 for s in state)


def test_env_reset_sets_power():
    """reset() встановлює power = 0.5"""
    env = MobileNetworkEnv()
    env.reset()
    assert env.power == pytest.approx(0.5)


def test_env_step_action_increase():
    """Дія 2 збільшує потужність"""
    env = MobileNetworkEnv()
    env.reset()
    initial_power = env.power
    env.step(2)
    assert env.power > initial_power or env.power == pytest.approx(1.0)


def test_env_step_action_decrease():
    """Дія 0 зменшує потужність"""
    env = MobileNetworkEnv()
    env.reset()
    env.power = 0.8
    env.step(0)
    assert env.power < 0.8 or env.power == pytest.approx(0.0)


def test_env_step_action_hold():
    """Дія 1 не змінює потужність"""
    env = MobileNetworkEnv()
    env.reset()
    env.power = 0.6
    env.step(1)
    assert env.power == pytest.approx(0.6)


def test_env_step_returns_tuple():
    """step() повертає (next_state, reward, done)"""
    env = MobileNetworkEnv()
    env.reset()
    result = env.step(1)
    assert len(result) == 3
    next_state, reward, done = result
    assert len(next_state) == 2
    assert isinstance(reward, float)
    assert isinstance(done, bool)


def test_env_reward_range():
    """Нагорода у допустимому діапазоні"""
    env = MobileNetworkEnv()
    env.reset()
    for action in [0, 1, 2]:
        env.reset()
        _, reward, _ = env.step(action)
        assert -3.0 <= reward <= 1.0


def test_env_power_clamp():
    """Потужність не виходить за межі [0, 1]"""
    env = MobileNetworkEnv()
    env.reset()
    env.power = 1.0
    env.step(2)  # спроба перевищити 1.0
    assert env.power <= 1.0

    env.power = 0.0
    env.step(0)  # спроба нижче 0.0
    assert env.power >= 0.0
