# Mobile Network Optimization Using AI

A web application that uses **multi-agent reinforcement learning** to tune the transmit power of mobile base stations. Each station gets its own Deep Q-Network agent, a central controller coordinates them, and a Flask dashboard lets you place stations on a map, run training, and watch it happen live.

Built as a Software Engineering diploma project at the National Aerospace University "KhAI" (Kharkiv, Ukraine).

> The user interface is in Ukrainian. Code, API and this documentation are in English.

---

## Features

- **Deep Q-learning agent.** A small Keras network learns to choose one of three actions (lower / hold / raise power) for a base station.
- **Multi-agent mode.** One agent per base station stored in the database, coordinated by a `CentralController`.
- **Live training log.** Episode rewards are streamed to the browser over WebSockets (Flask-SocketIO) and plotted with Chart.js.
- **Interactive network map.** Leaflet map with marker clustering. Right-click to add a station; edit power or delete from the popup; apply the optimiser to every station in one click.
- **Network designer.** A form with a preview map for adding new stations.
- **Dashboard.** KPI cards and a chart of reward per episode, read from the training history in SQLite.
- **LSTM traffic predictor (API only).** Experimental endpoints for training an LSTM on a traffic series and forecasting the next value.
- **Automated tests.** 37 pytest tests covering the environment, the RL functions, the database models and the REST API.

## Tech stack

| Layer | Technologies |
|---|---|
| Backend | Python 3.11, Flask 2.3, Flask-SQLAlchemy, Flask-SocketIO, eventlet |
| Machine learning | TensorFlow / Keras 2.13, NumPy |
| Database | SQLite |
| Frontend | Jinja2, Bootstrap 4, Leaflet + MarkerCluster, Chart.js, Socket.IO client |
| Testing | pytest, pytest-flask |

## How the optimisation works

Each base station is modelled as a small environment (`MobileNetworkEnv`):

| | Description |
|---|---|
| **State** | `[traffic, power]`, both normalised to 0–1 |
| **Actions** | `0` lower power by 0.1 · `1` hold · `2` raise power by 0.1 (power is clamped to 0–1) |
| **Reward** | `1 − |power − traffic| − (interference + energy_cost)` |
| **Episode** | 50 steps; traffic, interference and energy cost are re-sampled every step |

The reward is highest when the transmitted power matches the traffic demand: too little power under-serves users, too much wastes energy.

The agent is a Deep Q-Network (two hidden layers of 24 ReLU units) trained with the Bellman update `Q(s,a) ← r + γ·max Q(s′,·)` with γ = 0.95 and an ε-greedy policy whose ε decays from 1.0 towards 0.01.

In **multi-agent mode** (`/api/central_train`) every station in the database gets its own `Agent`. On each step the `CentralController` asks all agents for an action, applies them to their environments, and sends each agent its own transition to learn from.

## Architecture

```
Browser (Jinja2 pages, Leaflet, Chart.js, Socket.IO)
        │  HTTP / JSON                    ▲  WebSocket: new_log
        ▼                                 │
Flask app (app.py)
  ├── Page routes    /  /training  /map  /design_map  /dashboard
  ├── REST API       /api/...
  └── RL engine      MobileNetworkEnv · Agent · CentralController · build_model()
        │  SQLAlchemy
        ▼
SQLite (instance/network.db)
  ├── base_station       id, name, lat, lon, power, status
  └── training_history   id, episode, total_reward
```

## Project structure

```
.
├── app.py               # Flask app, models, RL environment, agents and routes
├── requirements.txt
├── instance/
│   └── network.db       # demo SQLite database (created on first run if missing)
├── templates/
│   ├── base.html        # layout, navigation, shared CSS/JS
│   ├── index.html       # landing page
│   ├── training.html    # training controls + live log + reward chart
│   ├── map.html         # network map, edit / delete / optimise stations
│   ├── design_map.html  # form for adding stations
│   └── dashboard.html   # KPIs and training history chart
└── tests/
    ├── test_env.py      # MobileNetworkEnv
    ├── test_rl.py       # model, action selection, reward, Agent, CentralController
    ├── test_models.py   # database models
    └── test_api.py      # page routes and REST API
```

## Getting started

### Requirements

- **Python 3.11.** The pinned `tensorflow==2.13.0` has no builds for Python 3.12 or newer.
- About 2 GB of free disk space for TensorFlow.

### Installation

```bash
git clone https://github.com/Yorvet22/Mobile-network-optimization-using-artificial-intelligence.git
cd Mobile-network-optimization-using-artificial-intelligence

python3.11 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Run

```bash
python app.py
```

Open <http://localhost:5000>. The repository includes a demo database with base stations across Ukraine. If the database is empty, the app seeds five demo stations on start-up.

> Training is CPU-heavy: one episode of single-agent training takes several seconds, and multi-agent training scales with the number of stations. Start with 5–10 episodes.

### Run the tests

```bash
pytest
```

>  **Back up `instance/network.db` before running the tests.** The test fixtures currently connect to this file instead of an in-memory database and drop all tables at the end, so the demo data is deleted. See [Known limitations](#known-limitations).

## REST API

| Method | Endpoint | Body (JSON) | Description |
|---|---|---|---|
| GET | `/api/state` | – | Random initial environment state |
| POST | `/api/train` | `{"episodes": 50}` | Train a single DQN agent (max 200 episodes); saves rewards to history |
| POST | `/api/central_train` | `{"episodes": 50}` | Multi-agent training over all stations (max 200 episodes) |
| GET | `/api/history` | – | Reward per episode |
| GET | `/api/training_log` | – | Same as `/api/history` |
| GET | `/api/report` | – | Total episodes and average reward |
| GET | `/api/basestations` | – | List all base stations |
| POST | `/api/add_station` | `{"name", "lat", "lon", "power"}` | Add a station |
| POST | `/api/update_station` | `{"id", "power", "name"}` | Update a station |
| DELETE | `/api/delete_station/<id>` | – | Delete a station |
| POST | `/api/optimize_map` | – | Apply one optimisation step to every station |
| POST | `/api/lstm_train` | `{"epochs": 10, "data": [...]}` | Train the LSTM traffic predictor |
| POST | `/api/lstm_predict` | `{"window": [24 values]}` | Forecast the next traffic value |

**WebSocket event:** `new_log` → `{"log": "Episode 12, Reward: 23.41"}`

Example:

```bash
curl -X POST http://localhost:5000/api/add_station \
     -H "Content-Type: application/json" \
     -d '{"name": "BS-Dublin-1", "lat": 53.3498, "lon": -6.2603, "power": 0.5}'
```

## Known limitations

This is a research prototype. These are the main things I would improve next:

- **Simplified environment.** Traffic, interference and energy cost are random values, and interference and energy cost do not depend on the chosen power. The model shows the approach rather than real radio behaviour.
- **Trained agents are not reused.** `/api/optimize_map` and the LSTM endpoints build a fresh, untrained model on every call instead of loading the trained one.
- **Training blocks the request.** Training runs synchronously inside the HTTP request and calls Keras once per step, so a default 50-episode run takes minutes (much longer in multi-agent mode). It should move to a background task with batched updates.
- **Short exploration schedule.** ε decays by 0.995 per episode, so after 50 episodes the agent still acts randomly about 78% of the time.
- **Tests use the real database.** The fixtures change the database URI after the app is initialised, so the tests run against `instance/network.db` and wipe it.
- **Input validation.** Invalid values (for example `"lat": "abc"`) return HTTP 500 instead of 400.
- **Configuration.** `SECRET_KEY`, `debug=True` and `cors_allowed_origins='*'` are hard-coded; they should come from environment variables.

## Roadmap

- Save trained agents and reuse them for map optimisation
- A more realistic environment: power-dependent energy cost and interference between neighbouring stations
- Background training jobs with progress over WebSockets
- Feed LSTM traffic forecasts into the agent's state
- Split `app.py` into modules (models, RL, API) using Flask blueprints
- Docker setup and CI with GitHub Actions

## Author

**Ivan Danylenko** · Software Engineering, National Aerospace University "KhAI"
[GitHub](https://github.com/Yorvet22) · [LinkedIn](https://www.linkedin.com/in/ivan-danylenko-ie)
