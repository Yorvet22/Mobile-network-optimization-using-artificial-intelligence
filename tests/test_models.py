"""
TDD — Фаза 1: Тести для DB-моделей
Тести написані ДО реалізації (RED стадія)
"""
import pytest
from app import app, db, BaseStation, TrainingHistory


@pytest.fixture
def client():
    app.config['TESTING'] = True
    app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///:memory:'
    with app.app_context():
        db.create_all()
        yield app.test_client()
        db.drop_all()


def test_base_station_creation(client):
    """BaseStation створюється з коректними полями"""
    with app.app_context():
        station = BaseStation(name='BS-01', lat=50.45, lon=30.52, power=0.5, status='not_optimized')
        db.session.add(station)
        db.session.commit()

        result = BaseStation.query.first()
        assert result is not None
        assert result.name == 'BS-01'
        assert result.lat == pytest.approx(50.45)
        assert result.lon == pytest.approx(30.52)
        assert result.power == pytest.approx(0.5)
        assert result.status == 'not_optimized'


def test_base_station_default_status(client):
    """BaseStation має дефолтний статус 'not_optimized'"""
    with app.app_context():
        station = BaseStation(name='BS-02', lat=50.0, lon=30.0)
        db.session.add(station)
        db.session.commit()

        result = BaseStation.query.filter_by(name='BS-02').first()
        assert result.status == 'not_optimized'
        assert result.power == pytest.approx(0.5)


def test_training_history_creation(client):
    """TrainingHistory зберігає episode та total_reward"""
    with app.app_context():
        record = TrainingHistory(episode=1, total_reward=42.5)
        db.session.add(record)
        db.session.commit()

        result = TrainingHistory.query.first()
        assert result is not None
        assert result.episode == 1
        assert result.total_reward == pytest.approx(42.5)


def test_multiple_stations(client):
    """Можна зберегти кілька станцій"""
    with app.app_context():
        for i in range(5):
            db.session.add(BaseStation(name=f'BS-{i}', lat=50.0 + i, lon=30.0 + i))
        db.session.commit()

        assert BaseStation.query.count() == 5


def test_station_update(client):
    """Оновлення power та status станції"""
    with app.app_context():
        station = BaseStation(name='BS-UPD', lat=50.0, lon=30.0, power=0.5)
        db.session.add(station)
        db.session.commit()

        station.power = 0.8
        station.status = 'optimized'
        db.session.commit()

        result = BaseStation.query.filter_by(name='BS-UPD').first()
        assert result.power == pytest.approx(0.8)
        assert result.status == 'optimized'
