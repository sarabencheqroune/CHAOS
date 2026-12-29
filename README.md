# CHAOS — Predicting the Unpredictable

**Order inside chaos. Learn the dynamics. Discover the limits of prediction.**

CHAOS is an end-to-end scientific machine learning project that investigates the boundary between deterministic behavior and practical predictability. It combines nonlinear dynamics, numerical simulation, recurrent neural networks, time-series forecasting and interactive scientific visualization.

The central question is simple: **if a system follows known mathematical laws, how long can a machine learning model reliably predict its future?**

Rather than relying on an external dataset, CHAOS generates its own data from differential equations, trains forecasting models on simulated trajectories and measures how quickly their predictions diverge from the numerical reference.

## What CHAOS does

| Feature | Description |
| --- | --- |
| **Deterministic chaos** | Explore fixed points, periodic behavior, bifurcations and Lyapunov exponents through the logistic map. |
| **Physical simulation** | Generate and validate trajectories of the Lorenz attractor and the double pendulum. |
| **The butterfly effect** | Compare trajectories initialized with nearly identical states and measure their separation over time. |
| **Neural forecasting** | Train LSTM and GRU models to predict the next state from recent observations. |
| **Recursive prediction** | Compare 250-step autonomous forecasts with the numerical reference and two simple baselines. |
| **Predictability horizon** | Estimate how long forecasts remain within an error tolerance, with trajectory-level bootstrap intervals. |
| **Interactive dashboard** | Explore animated dynamics, forecast trajectories, error accumulation and reliability curves. |

## System architecture

```mermaid
flowchart TD
    A[Nonlinear dynamical systems] --> B[Numerical simulation and validation]
    A --> C[Independent perturbation experiments]
    B --> D[Trajectory-level train / validation / test split]
    D --> E[Feature encoding and training-only scaling]
    E --> F[LSTM forecasting]
    E --> G[GRU forecasting]
    E --> H[Persistence and constant-rate baselines]
    F --> I[Held-out one-step and recursive evaluation]
    G --> I
    H --> I
    I --> J[Predictability horizon and bootstrap uncertainty]
    C --> K[Verified dashboard export]
    I --> K
    J --> K
    K --> L[FastAPI]
    L --> M[Interactive CHAOS frontend]
```

## The systems

### 1. Logistic map

A discrete nonlinear recurrence introduces deterministic chaos:

```math
x_{n+1}=r x_n(1-x_n)
```

Changing the parameter produces stable, periodic and chaotic behavior. The logistic map is used for mathematical exploration, not as a neural forecasting dataset.

### 2. Lorenz attractor

A three-dimensional dynamical system originally developed as a simplified model of convection:

```math
\begin{aligned}
\dot{x}&=\sigma(y-x)\\
\dot{y}&=x(\rho-z)-y\\
\dot{z}&=xy-\beta z
\end{aligned}
```

The simulations use the classical parameters σ = 10, ρ = 28 and β = 8/3.

### 3. Double pendulum

Two point masses connected by ideal rigid rods form a nonlinear mechanical system. The physical state contains two angles and two angular velocities. The forecasting representation encodes each angle with sine and cosine to avoid artificial discontinuities when an angle wraps around.

The simulation checks energy conservation, rod lengths and short-time numerical convergence.

## Dataset

All continuous-system data are generated locally using SciPy's DOP853 numerical integrator. **No dataset download is required.**

| Statistic | Value |
| --- | ---: |
| Continuous systems | 2 |
| Trajectories per system | 80 |
| Total trajectories | 160 |
| Samples per trajectory | 2,501 |
| Total sampled states | 400,160 |
| Sampling interval | 0.02 |
| Training windows (both systems) | 62,848 |
| Validation windows (both systems) | 3,936 |
| Test windows (both systems) | 3,936 |
| Test rollout anchors (both systems) | 144 |
| Independent perturbation pairs | 12 per system |

Each system uses a trajectory-disjoint 80/10/10 split: 64 training, 8 validation and 8 test trajectories. The split is performed before window creation to avoid overlapping time-series contexts across partitions. Scaling statistics are fitted only on the training split.

Lorenz time is measured in model-time units; double-pendulum time is measured in seconds.

## Forecasting methodology

Two neural architectures are trained separately for each system, producing four trained models:

- **LSTM (Long Short-Term Memory):** a gated recurrent network with a cell state.
- **GRU (Gated Recurrent Unit):** a gated recurrent network with a more compact state architecture.

Both learn scaled state increments rather than directly predicting absolute states. Each receives 50 observed samples and predicts the next state.

| Configuration | Value |
| --- | --- |
| Input context | 50 samples |
| Recurrent layers | 1 |
| Hidden units | 48 |
| Batch size | 512 |
| Maximum epochs | 10 |
| Optimizer | AdamW |
| Learning rate | 0.002 |
| Weight decay | 0.00001 |
| Gradient clipping | Norm 1.0 |
| Early-stopping patience | 3 |
| Recorded training device | CPU |

The four recorded training runs took approximately 92 seconds in total, excluding simulation, preparation and evaluation. Runtime depends on the hardware and environment.

The networks are compared with two non-learned baselines:

- **Persistence:** repeat the last observed state.
- **Constant rate:** extrapolate the current rate of change.

One-step evaluation uses real observations for each forecast context. Recursive evaluation starts with 50 true samples and then feeds predictions back into the model for 250 steps, without replacing them with future true states.

## Experimental results

### One-step forecasting

Held-out standardized root mean squared error (RMSE). Lower is better.

| Method | Lorenz RMSE | Double pendulum RMSE |
| --- | ---: | ---: |
| Persistence | 0.148606 | 0.089190 |
| Constant rate | 0.040192 | 0.054909 |
| LSTM | **0.002389** | **0.012306** |
| GRU | 0.002798 | 0.014084 |

Relative to persistence, the LSTM reduces one-step RMSE by **98.39% for Lorenz** and **86.20% for the double pendulum**.

### Recursive forecasting

Held-out standardized RMSE across the 250-step rollout, and at the final step (5 model-time units or seconds).

| Method | Lorenz overall | Lorenz final | Pendulum overall | Pendulum final |
| --- | ---: | ---: | ---: | ---: |
| Persistence | 1.3476 | 1.4832 | 1.3624 | 1.4436 |
| Constant rate | 19.2867 | 33.3808 | 1.4062 | 1.4351 |
| LSTM | 0.9394 | 1.4161 | **1.1318** | **1.3711** |
| GRU | **0.7869** | **1.1723** | 3.2798 | 7.5885 |

The LSTM performs best on one-step prediction for both systems. However, the GRU performs best on recursive Lorenz forecasts, while the LSTM is more stable on double-pendulum rollouts.

**Accurate short-term prediction does not guarantee reliable autonomous forecasting.**

### Predictability horizon

CHAOS defines reliability as the proportion of test forecasts that have not yet crossed a chosen normalized physical-distance threshold. A forecast remains classified as failed after its first threshold crossing.

The 80% reliable horizon is the last sampled time at which at least 80% of forecasts remain within the tolerance.

| System | Method | Threshold 0.10 | Threshold 0.25 | Threshold 0.50 |
| --- | --- | ---: | ---: | ---: |
| Lorenz | Persistence | 0.00 | 0.00 | 0.04 |
| Lorenz | Constant rate | 0.02 | 0.04 | 0.06 |
| Lorenz | LSTM | **0.54** | 0.82 | 1.08 |
| Lorenz | GRU | 0.50 | **0.94** | **1.42** |
| Double pendulum | Persistence | 0.00 | 0.02 | 0.04 |
| Double pendulum | Constant rate | 0.00 | 0.02 | 0.04 |
| Double pendulum | LSTM | **0.06** | **0.16** | **0.36** |
| Double pendulum | GRU | **0.06** | **0.16** | 0.28 |

Values are Lorenz model-time units or double-pendulum seconds. The bootstrap analysis resamples entire trajectories rather than treating correlated rollout anchors as independent. The resulting horizons depend on the selected tolerance, test ensemble and forecasting protocol; they are not universal physical limits.

## Interactive web application

The dashboard translates the scientific experiments into four interactive views:

| View | Experience |
| --- | --- |
| **Overview** | Animated particle rendering of the Lorenz attractor and project statistics. |
| **Dynamics** | Explore Lorenz and pendulum trajectories, control playback and visualize the butterfly effect. |
| **Forecast** | Select held-out cases and signals, compare neural and baseline predictions, and inspect aggregate error metrics. |
| **Horizon** | Change the error threshold and compare empirical reliability, prediction horizons and bootstrap intervals. |

The application uses FastAPI and a custom HTML, CSS and JavaScript frontend. It loads a checksum-verified JSON export produced by notebook 10. The interactive figures use recorded numerical results; no training or live inference is required to browse them.

## Project structure

```text
CHAOS/
├── app/
│   ├── main.py
│   ├── requirements-app.txt
│   └── static/
│       ├── index.html
│       ├── style.css
│       └── app.js
├── notebooks/
│   ├── 01_CHAOS_Exploration.ipynb
│   ├── 02_CHAOS_Lorenz_Attractor.ipynb
│   ├── 03_CHAOS_Double_Pendulum.ipynb
│   ├── 04_CHAOS_Butterfly_Effect.ipynb
│   ├── 05_CHAOS_Data_Preparation.ipynb
│   ├── 06_CHAOS_LSTM_Forecasting.ipynb
│   ├── 07_CHAOS_GRU_Forecasting.ipynb
│   ├── 08_CHAOS_Model_Evaluation.ipynb
│   ├── 09_CHAOS_Predictability_Horizon.ipynb
│   └── 10_CHAOS_Scientific_Visualization.ipynb
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── results/
├── requirements.txt
├── CHAOS_Report.pdf
└── README.md
```

The data, model and result directories contain generated artifacts; depending on which files are committed, some may need to be regenerated locally.

## Getting started

### 1. Prepare the environment

From the project root, using Python 3.12 (the version used to develop the project):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r app/requirements-app.txt
```

### 2. Reproduce the experiments

Register the notebook kernel and open Jupyter:

```bash
python -m ipykernel install --user --name chaos --display-name "Python (CHAOS)"
python -m jupyter lab
```

Select **Python (CHAOS)** and run notebooks 01 through 10 in numerical order, saving the outputs. The sequence generates the synthetic datasets, trains the models, evaluates them and exports the dashboard.

If JupyterLab is not available in the installed environment, install it with `python -m pip install jupyterlab`.

### 3. Launch the dashboard

If these two matching files are already present, you can launch the application without rerunning training:

- `results/chaos_dashboard.json`
- `results/chaos_dashboard_manifest.json`

With the virtual environment activated, run:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8002
```

Open **[http://127.0.0.1:8002](http://127.0.0.1:8002)**.

To verify the data is available:

```bash
curl http://127.0.0.1:8002/api/health
```

If a 503 response occurs because the artifacts are missing or inconsistent, regenerate both dashboard files by running notebook 10 with its required upstream artifacts present. Stop the server with Ctrl+C.

## Technologies

| Area | Tools |
| --- | --- |
| Numerical simulation | Python, NumPy, SciPy |
| Data preparation | pandas, NumPy, scikit-learn |
| Deep learning | PyTorch |
| Scientific visualization | Matplotlib, Plotly |
| Research workflow | Jupyter Notebooks |
| Backend | FastAPI, Uvicorn |
| Frontend | HTML, CSS, JavaScript, Canvas |

## Scientific scope and limitations

CHAOS studies synthetic trajectories at fixed physical parameters. It does not model real-world observation noise, unknown system parameters or externally forced motion. Small test ensembles and recursive error accumulation limit the conclusions that can be drawn. The networks learn approximate local transitions; they are not guaranteed to conserve physical invariants or discover exact governing equations.

The project demonstrates the difference between numerical determinism, statistical forecasting accuracy and operational predictability.

## Report

The accompanying [CHAOS technical report](CHAOS_Report.pdf) provides detailed mathematical derivations, simulation validation, model configurations, evaluation tables, reliability analysis and frontend screenshots.

## Author

**Sara Bencheqroune**

Scientific machine learning · Nonlinear dynamics · Time-series forecasting · Interactive data visualization
