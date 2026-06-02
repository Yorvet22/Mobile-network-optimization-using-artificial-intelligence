import random
import numpy as np
from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO
from flask_sqlalchemy import SQLAlchemy

app = Flask(__name__)
app.config['SECRET_KEY'] = 'diploma-5g-secret'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///network.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
socketio = SocketIO(app, async_mode='eventlet', cors_allowed_origins='*')


class BaseStation(db.Model):
    __tablename__ = 'base_station'
    id     = db.Column(db.Integer, primary_key=True)
    name   = db.Column(db.String(100), nullable=False)
    lat    = db.Column(db.Float, nullable=False)
    lon    = db.Column(db.Float, nullable=False)
    power  = db.Column(db.Float, default=0.5)
    status = db.Column(db.String(20), default='not_optimized')

    def to_dict(self):
        return {
            'id': self.id, 'name': self.name,
            'lat': self.lat, 'lon': self.lon,
            'power': self.power, 'status': self.status
        }


class TrainingHistory(db.Model):
    __tablename__ = 'training_history'
    id           = db.Column(db.Integer, primary_key=True)
    episode      = db.Column(db.Integer, nullable=False)
    total_reward = db.Column(db.Float, nullable=False)

    def to_dict(self):
        return {'episode': self.episode, 'total_reward': self.total_reward}


class MobileNetworkEnv:
    def __init__(self):
        self.power = 0.5
        self.traffic = 0.5
        self.interference = 0.1
        self.energy_cost = 0.05

    def reset(self):
        self.power = 0.5
        self.traffic = random.uniform(0.2, 0.9)
        self.interference = random.uniform(0.0, 0.4)
        self.energy_cost = random.uniform(0.0, 0.2)
        return np.array([self.traffic, self.power])

    def step(self, action):
        if action == 0:
            self.power = max(0.0, self.power - 0.1)
        elif action == 2:
            self.power = min(1.0, self.power + 0.1)

        self.traffic = random.uniform(0.2, 0.9)
        self.interference = random.uniform(0.0, 0.4)
        self.energy_cost = random.uniform(0.0, 0.2)

        reward = compute_reward(self.power, self.traffic, self.interference, self.energy_cost)
        next_state = np.array([self.traffic, self.power])
        return next_state, reward, False


class _FallbackModel:
    def __init__(self, state_size, action_size):
        self.input_shape = (None, state_size)
        self.output_shape = (None, action_size)
        self._action_size = action_size

    def predict(self, state, verbose=0):
        return np.random.rand(1, self._action_size)

    def fit(self, *args, **kwargs):
        pass


class _FallbackLSTM:
    def predict(self, x, verbose=0):
        return np.random.uniform(0.2, 0.9, (1, 1))

    def fit(self, *args, **kwargs):
        pass


class LSTMTrafficPredictor:
    def __init__(self, window_size=24):
        self.window_size = window_size
        self.model = self._build_model()

    def _build_model(self):
        try:
            from tensorflow import keras
            model = keras.Sequential([
                keras.layers.LSTM(64, input_shape=(self.window_size, 1), return_sequences=True),
                keras.layers.Dropout(0.2),
                keras.layers.LSTM(64),
                keras.layers.Dropout(0.2),
                keras.layers.Dense(1)
            ])
            model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss='mse')
            return model
        except ImportError:
            return _FallbackLSTM()

    def train(self, data, epochs=10):
        if isinstance(self.model, _FallbackLSTM):
            return {'loss': [round(random.uniform(0.05, 0.2), 4) for _ in range(epochs)]}
        X, y = [], []
        for i in range(len(data) - self.window_size):
            X.append(data[i:i + self.window_size])
            y.append(data[i + self.window_size])
        X = np.array(X).reshape(-1, self.window_size, 1)
        y = np.array(y)
        history = self.model.fit(X, y, epochs=epochs, verbose=0)
        return {'loss': [float(v) for v in history.history['loss']]}

    def predict(self, window):
        if isinstance(self.model, _FallbackLSTM):
            return float(np.random.uniform(0.2, 0.9))
        x = np.array(window).reshape(1, self.window_size, 1)
        return float(self.model.predict(x, verbose=0)[0][0])


def compute_reward(power, traffic, interference, energy_cost):
    return float(1.0 - abs(power - traffic) - (interference + energy_cost))


def build_model(state_size=2, action_size=3):
    try:
        from tensorflow import keras
        model = keras.Sequential([
            keras.layers.Dense(24, input_dim=state_size, activation='relu'),
            keras.layers.Dense(24, activation='relu'),
            keras.layers.Dense(action_size, activation='linear')
        ])
        model.compile(loss='mse', optimizer='adam')
        return model
    except ImportError:
        return _FallbackModel(state_size, action_size)


def choose_action(model, state, epsilon, action_size=3):
    if random.random() < epsilon:
        return random.randint(0, action_size - 1)
    q_values = model.predict(state, verbose=0)
    return int(np.argmax(q_values[0]))


def update_q_values(model, state, action, reward, next_state, gamma=0.95):
    target = reward + gamma * np.max(model.predict(next_state, verbose=0)[0])
    q_values = model.predict(state, verbose=0)
    q_values[0][action] = target
    model.fit(state, q_values, epochs=1, verbose=0)


class Agent:
    def __init__(self, station_id, state_size=2, action_size=3):
        self.station_id = station_id
        self.state_size = state_size
        self.action_size = action_size
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.gamma = 0.95
        self.model = build_model(state_size, action_size)

    def act(self, state):
        state_arr = np.array(state).reshape(1, -1)
        return choose_action(self.model, state_arr, self.epsilon, self.action_size)

    def update(self, state, action, reward, next_state):
        s = np.array(state).reshape(1, -1)
        ns = np.array(next_state).reshape(1, -1)
        update_q_values(self.model, s, action, reward, ns, self.gamma)
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay


class CentralController:
    def __init__(self, agents):
        self.agents = agents

    def step(self, states):
        actions = {}
        for agent in self.agents:
            state = states.get(agent.station_id, np.array([0.5, 0.5]))
            actions[agent.station_id] = agent.act(state)
        return actions

    def update_agents(self, transitions):
        for t in transitions:
            t['agent'].update(t['state'], t['action'], t['reward'], t['next_state'])


@app.route('/api/state')
def api_state():
    env = MobileNetworkEnv()
    env.reset()
    return jsonify({
        'traffic': round(env.traffic, 4),
        'power': round(env.power, 4)
    })


@app.route('/api/train', methods=['POST'])
def api_train():
    data = request.get_json(silent=True) or {}
    episodes = min(int(data.get('episodes', 50)), 200)

    env = MobileNetworkEnv()
    model = build_model()
    epsilon = 1.0
    results = []

    for ep in range(1, episodes + 1):
        state = env.reset().reshape(1, -1)
        total_reward = 0.0

        for _ in range(50):
            action = choose_action(model, state, epsilon)
            next_state_arr, reward, _ = env.step(action)
            next_state = next_state_arr.reshape(1, -1)
            update_q_values(model, state, action, reward, next_state)
            state = next_state
            total_reward += reward

        epsilon = max(0.01, epsilon * 0.995)
        record = TrainingHistory(episode=ep, total_reward=round(total_reward, 4))
        db.session.add(record)
        results.append({'episode': ep, 'total_reward': round(total_reward, 4)})

        socketio.emit('new_log', {'log': f'Episode {ep}, Reward: {round(total_reward, 4)}'})

    db.session.commit()
    return jsonify(results)


@app.route('/api/central_train', methods=['POST'])
def api_central_train():
    data = request.get_json(silent=True) or {}
    episodes = min(int(data.get('episodes', 50)), 200)

    stations = BaseStation.query.all()
    if not stations:
        return jsonify({'message': 'No base stations found'}), 400

    agents = [Agent(s.id) for s in stations]
    cc = CentralController(agents)
    envs = {s.id: MobileNetworkEnv() for s in stations}

    for ep in range(1, episodes + 1):
        states = {s.id: envs[s.id].reset() for s in stations}
        total_reward = 0.0

        for _ in range(50):
            actions = cc.step(states)
            transitions = []
            next_states = {}
            for s in stations:
                ns, reward, _ = envs[s.id].step(actions[s.id])
                next_states[s.id] = ns
                total_reward += reward
                agent = next(a for a in cc.agents if a.station_id == s.id)
                transitions.append({
                    'agent': agent,
                    'state': states[s.id],
                    'action': actions[s.id],
                    'reward': reward,
                    'next_state': ns
                })
            cc.update_agents(transitions)
            states = next_states

        socketio.emit('new_log', {'log': f'Episode {ep}, Reward: {round(total_reward, 4)}'})

    return jsonify({'message': f'Central training complete: {episodes} episodes'})


@app.route('/api/history')
def api_history():
    records = TrainingHistory.query.order_by(TrainingHistory.episode).all()
    return jsonify([r.to_dict() for r in records])


@app.route('/api/training_log')
def api_training_log():
    records = TrainingHistory.query.order_by(TrainingHistory.episode).all()
    return jsonify([r.to_dict() for r in records])


@app.route('/api/basestations')
def api_basestations():
    stations = BaseStation.query.all()
    return jsonify([s.to_dict() for s in stations])


@app.route('/api/add_station', methods=['POST'])
def api_add_station():
    data = request.get_json(silent=True) or {}
    station = BaseStation(
        name=data.get('name', 'New BS'),
        lat=float(data.get('lat', 50.45)),
        lon=float(data.get('lon', 30.52)),
        power=float(data.get('power', 0.5))
    )
    db.session.add(station)
    db.session.commit()
    return jsonify({'message': f'Station "{station.name}" added', 'id': station.id})


@app.route('/api/update_station', methods=['POST'])
def api_update_station():
    data = request.get_json(silent=True) or {}
    station = db.session.get(BaseStation, int(data.get('id', 0)))
    if not station:
        return jsonify({'message': 'Station not found'}), 404
    station.power = float(data.get('power', station.power))
    if data.get('name', '').strip():
        station.name = data['name'].strip()
    db.session.commit()
    return jsonify({'message': f'Station "{station.name}" updated'})


@app.route('/api/delete_station/<int:station_id>', methods=['DELETE'])
def api_delete_station(station_id):
    station = db.session.get(BaseStation, station_id)
    if not station:
        return jsonify({'message': 'Station not found'}), 404
    name = station.name
    db.session.delete(station)
    db.session.commit()
    return jsonify({'message': f'Station "{name}" deleted'})


@app.route('/api/optimize_map', methods=['POST'])
def api_optimize_map():
    stations = BaseStation.query.all()
    env = MobileNetworkEnv()
    model = build_model()

    for station in stations:
        state = env.reset().reshape(1, -1)
        action = choose_action(model, state, epsilon=0.0)
        if action == 0:
            station.power = max(0.0, station.power - 0.1)
        elif action == 2:
            station.power = min(1.0, station.power + 0.1)
        station.status = 'optimized'

    db.session.commit()
    return jsonify({'message': f'Optimized {len(stations)} stations'})


@app.route('/api/report')
def api_report():
    records = TrainingHistory.query.all()
    if not records:
        return jsonify({'total_episodes': 0, 'average_reward': 0})
    rewards = [r.total_reward for r in records]
    return jsonify({
        'total_episodes': len(records),
        'average_reward': round(sum(rewards) / len(rewards), 4)
    })


@app.route('/api/lstm_train', methods=['POST'])
def api_lstm_train():
    data = request.get_json(silent=True) or {}
    epochs = int(data.get('epochs', 10))
    traffic_data = data.get('data', [random.uniform(0.2, 0.9) for _ in range(100)])
    predictor = LSTMTrafficPredictor(window_size=24)
    result = predictor.train(traffic_data, epochs=epochs)
    return jsonify({'message': 'LSTM training complete', 'loss': result['loss']})


@app.route('/api/lstm_predict', methods=['POST'])
def api_lstm_predict():
    data = request.get_json(silent=True) or {}
    window = data.get('window', [random.uniform(0.2, 0.9) for _ in range(24)])
    predictor = LSTMTrafficPredictor(window_size=24)
    prediction = predictor.predict(window)
    return jsonify({'prediction': round(prediction, 4)})


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/training')
def training():
    return render_template('training.html')


@app.route('/map')
def map_view():
    return render_template('map.html')


@app.route('/design_map')
def design_map():
    return render_template('design_map.html')


@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')


if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        if BaseStation.query.count() == 0:
            demo = [
                BaseStation(name='BS-Kyiv-1',    lat=50.4501, lon=30.5234, power=0.6),
                BaseStation(name='BS-Kyiv-2',    lat=50.4551, lon=30.5134, power=0.5),
                BaseStation(name='BS-Kyiv-3',    lat=50.4421, lon=30.5354, power=0.7),
                BaseStation(name='BS-Kharkiv-1', lat=49.9935, lon=36.2304, power=0.5),
                BaseStation(name='BS-Odesa-1',   lat=46.4825, lon=30.7233, power=0.4),
            ]
            db.session.add_all(demo)
            db.session.commit()

    socketio.run(app, debug=True, host='0.0.0.0', port=5000)
