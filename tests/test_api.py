import pytest
import json
from app import app, db, BaseStation, TrainingHistory


@pytest.fixture
def client():
    app.config['TESTING'] = True
    app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///:memory:'
    with app.app_context():
        db.create_all()
        db.session.add(BaseStation(name='TestBS', lat=50.45, lon=30.52, power=0.5))
        db.session.add(TrainingHistory(episode=1, total_reward=10.0))
        db.session.add(TrainingHistory(episode=2, total_reward=20.0))
        db.session.commit()
        yield app.test_client()
        db.drop_all()


def test_index_page(client):
    r = client.get('/')
    assert r.status_code == 200


def test_training_page(client):
    r = client.get('/training')
    assert r.status_code == 200


def test_map_page(client):
    r = client.get('/map')
    assert r.status_code == 200


def test_design_map_page(client):
    r = client.get('/design_map')
    assert r.status_code == 200


def test_dashboard_page(client):
    r = client.get('/dashboard')
    assert r.status_code == 200


def test_api_state(client):
    r = client.get('/api/state')
    assert r.status_code == 200
    data = json.loads(r.data)
    assert 'traffic' in data
    assert 'power' in data


def test_api_basestations(client):
    r = client.get('/api/basestations')
    assert r.status_code == 200
    data = json.loads(r.data)
    assert isinstance(data, list)
    assert len(data) >= 1
    assert 'name' in data[0]
    assert 'lat' in data[0]
    assert 'lon' in data[0]


def test_api_add_station(client):
    payload = {'name': 'NewBS', 'lat': 51.0, 'lon': 31.0, 'power': 0.7}
    r = client.post('/api/add_station',
                    data=json.dumps(payload),
                    content_type='application/json')
    assert r.status_code == 200
    data = json.loads(r.data)
    assert 'message' in data

    check = client.get('/api/basestations')
    stations = json.loads(check.data)
    names = [s['name'] for s in stations]
    assert 'NewBS' in names


def test_api_update_station(client):
    with app.app_context():
        station = BaseStation.query.first()
        station_id = station.id

    r = client.post('/api/update_station',
                    data=json.dumps({'id': station_id, 'power': 0.9}),
                    content_type='application/json')
    assert r.status_code == 200
    data = json.loads(r.data)
    assert 'message' in data


def test_api_history(client):
    r = client.get('/api/history')
    assert r.status_code == 200
    data = json.loads(r.data)
    assert isinstance(data, list)
    assert len(data) == 2
    assert 'episode' in data[0]
    assert 'total_reward' in data[0]


def test_api_report(client):
    r = client.get('/api/report')
    assert r.status_code == 200
    data = json.loads(r.data)
    assert 'total_episodes' in data
    assert 'average_reward' in data
    assert data['total_episodes'] == 2
    assert data['average_reward'] == pytest.approx(15.0)


def test_api_optimize_map(client):
    r = client.post('/api/optimize_map')
    assert r.status_code == 200
    data = json.loads(r.data)
    assert 'message' in data


def test_api_train_short(client):
    r = client.post('/api/train',
                    data=json.dumps({'episodes': 2}),
                    content_type='application/json')
    assert r.status_code == 200
    data = json.loads(r.data)
    assert isinstance(data, list)
    assert len(data) == 2
    assert 'total_reward' in data[0]
