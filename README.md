# Adaptive Handover for Hybrid Terrestrial–LEO IoT Connectivity

## Overview

This project is a Python-based simulation of adaptive handover strategies between terrestrial cellular connectivity and Low Earth Orbit (LEO) satellite connectivity for remote IoT deployments.

The system follows a terrestrial-first approach: the terrestrial link is preferred while its quality is acceptable, while a LEO satellite link is considered as an alternative when the terrestrial connection deteriorates or becomes unavailable. The model also evaluates the return to terrestrial connectivity after recovery.

Three handover strategies are compared:

- **Reactive:** Initiates a handover after the terrestrial RSSI falls below a configured threshold.
- **Proactive Linear:** Estimates the RSSI trend using a sliding-window linear regression and predicts the time remaining before the threshold is reached.
- **Proactive Holt:** Estimates the RSSI level and trend using Holt's linear exponential smoothing method.

The simulation evaluates link availability, packet loss, handover behavior, traffic priorities, and an estimated connectivity-management energy cost.

> **Scope:** This repository contains a simulation model, not a deployed gateway or a validated connection to a real cellular or satellite network. Link conditions, satellite visibility, traffic, handover delays, and energy parameters are generated or assigned using the assumptions documented below.

## Objectives

- Model a hybrid terrestrial and LEO satellite connectivity scenario for remote IoT applications.
- Compare reactive and predictive handover strategies.
- Evaluate the effect of traffic priority on proactive handover timing.
- Track packet loss, availability, handover events, and ping-pong indicators.
- Estimate handover and monitoring energy under explicit current, voltage, and timing assumptions.
- Apply paired statistical comparisons to simulation realizations.

## System Model

### Network States

The simulation uses four connection states:

| State | Description |
|---|---|
| `TERRESTRE` | The terrestrial link is being used. |
| `PREPARANDO_NTN` | A handover to the non-terrestrial network is in progress. |
| `SATELITAL` | The LEO satellite link is being used. |
| `SIN_ENLACE` | Neither modeled link is available. |

The model includes handover cooldown and return-stability timers to reduce rapid switching.

```mermaid
stateDiagram-v2
    [*] --> TERRESTRE
    TERRESTRE --> PREPARANDO_NTN: Handover trigger and LEO visible
    TERRESTRE --> SIN_ENLACE: Terrestrial unavailable and no LEO visibility
    PREPARANDO_NTN --> SATELITAL: Handover completes and satellite remains visible
    PREPARANDO_NTN --> TERRESTRE: Handover aborts and terrestrial is available
    PREPARANDO_NTN --> SIN_ENLACE: Handover aborts and terrestrial is unavailable
    SATELITAL --> TERRESTRE: Terrestrial link recovers and remains stable
    SATELITAL --> SIN_ENLACE: Satellite no longer visible and terrestrial unavailable
    SIN_ENLACE --> TERRESTRE: Terrestrial link recovers
```

### 1. Terrestrial Link Model

The terrestrial RSSI is generated synthetically using a log-distance path-loss model, correlated shadowing, and randomly generated outage periods.

Main parameters include:

| Parameter | Value |
|---|---:|
| Reference RSSI | -50 dBm |
| Reference distance | 1 km |
| Modeled base-station distance | 8 km |
| Path-loss exponent | 3.5 |
| Shadowing standard deviation | 8 dB |
| Shadowing correlation coefficient (AR(1)) | 0.95 |
| Handover RSSI threshold | -95 dBm |
| Terrestrial recovery threshold | -90 dBm |

The terrestrial outage process is stochastic; the resulting RSSI trace is not a measurement from a real cellular network.

### 2. LEO Satellite Visibility Model

The satellite visibility calculation uses a simplified orbital geometry model.

| Parameter | Value |
|---|---:|
| Number of satellites | 20 |
| Orbital altitude | 500 km |
| Inclination | 53° |
| Minimum elevation angle | 10° |
| Observer latitude | -23.5° |
| Observer longitude | -68.0° |

For the supplied simulation run, the calculated maximum satellite elevation met the minimum elevation condition during **22.06%** of the simulated two-hour interval.

This percentage is specific to the simplified constellation geometry and observer coordinates configured in the code. It should not be interpreted as measured or guaranteed real-world satellite coverage.

### 3. Traffic Model and Priorities

Packets are generated at approximately 30-second intervals with a random timing variation of ±2 seconds.

Three traffic priorities are modeled:

| Class | Description | Traffic Share | Proactive Prediction Horizon |
|---|---|---:|---:|
| P0 | High priority | 20% | 90 s |
| P1 | Medium priority | 50% | 60 s |
| P2 | Low priority | 30% | 45 s |

The priority class affects the prediction horizon used by the proactive strategies. This is not a complete packet scheduler or bandwidth-reservation mechanism.

### 4. Handover Strategies

#### Reactive Handover

The reactive strategy waits until terrestrial RSSI falls below -95 dBm before triggering a handover, provided that a satellite is visible and the cooldown condition is satisfied.

#### Proactive Linear

The linear strategy estimates the RSSI slope over a 20-sample window. It calculates an estimated time to the terrestrial RSSI threshold and compares that time with the prediction horizon associated with the next traffic priority.

It can also trigger when the RSSI threshold is crossed or when the packet error rate (PER) condition is met.

#### Proactive Holt

The Holt strategy estimates signal level and trend using Holt's linear exponential smoothing method, with:

- Alpha: 0.45
- Beta: 0.20

It uses the same general proactive decision framework, but the trend estimate is obtained from the Holt predictor rather than the sliding-window linear regression.

#### Shared Decision Parameters

| Parameter | Value |
|---|---:|
| RSSI handover threshold | -95 dBm |
| RSSI recovery threshold | -90 dBm |
| PER trigger threshold | 5% |
| PER window | 20 packets |
| Handover cooldown | 30 s |
| Terrestrial recovery dwell time | 30 s |
| Ping-pong observation window | 120 s |

The terrestrial soft packet-loss margin is configured to zero in this run. Therefore, the model does not add gradual terrestrial packet loss while the terrestrial link remains available; terrestrial losses mainly occur when the modeled link is unavailable.

### 5. Energy Model

The simulation estimates connectivity-management energy using the following assumptions:

| Parameter | Value |
|---|---:|
| Battery voltage used in the estimate | 3.7 V |
| Receiver current | 12 mA |
| Satellite transmit current | 220 mA |
| Additional reactive handover time | 2 s |

The reported `E_HO` and `E_total` values are model-derived estimates. `E_total` combines modeled handover-event energy, aborted-handover energy, and monitoring energy. It is not a measurement of total device energy consumption and does not represent a complete power model of a real IoT terminal or satellite modem.

## Simulation Configuration

The supplied run used:

| Setting | Value |
|---|---:|
| Simulation duration per realization | 7,200 s (2 hours) |
| Random seeds / realizations | 20 |
| Satellite-count scenario | 20 satellites |
| Bootstrap resamples | 500 |
| Parallel workers | Up to 4 |
| Random-number comparison | Common random numbers enabled |

The three strategies are evaluated using paired realizations so that they share the same generated terrestrial conditions and traffic for each seed.

## Results

The following table reproduces the supplied development/validation run. Values are reported as **mean [95% bootstrap confidence interval]** across the 20 realizations.

| Metric | Reactive | Proactive Linear | Proactive Holt |
|---|---:|---:|---:|
| Handover latency, L_t (ms) † | 12,651.34 [12,399.40, 12,892.49] | 6,492.40 [6,390.87, 6,596.82] | 6,592.85 [6,440.64, 6,723.35] |
| Packet loss rate, PLR (%) | 12.50 [11.34, 13.88] | 14.38 [13.48, 15.30] | 15.12 [14.18, 16.04] |
| Handover energy, E_HO (mJ) † | 11,926.19 [11,721.11, 12,122.49] | 5,284.81 [5,202.17, 5,369.81] | 5,366.58 [5,242.68, 5,472.81] |
| Availability, A (%) | 88.41 [87.50, 89.27] | 89.62 [88.75, 90.48] | 89.68 [88.85, 90.54] |
| Ping-pong indicator (%) ‡ | 44.69 [37.73, 51.88] | 66.24 [61.55, 70.30] | 52.29 [46.15, 58.00] |
| Management energy estimate, E_total (mJ) § | 399,359.00 [389,270.00, 410,616.91] | 367,072.86 [363,743.77, 371,044.23] | 352,998.12 [351,294.54, 354,522.23] |
| Strict NTN ping-pong indicator (%) ‡ | 26.21 [19.03, 33.83] | 33.34 [28.18, 39.01] | 5.24 [2.26, 8.21] |

**Metric interpretation:**

- † Handover latency and per-handover energy are directly determined by the latency ranges assigned to each strategy. They are not independent evidence that one handover algorithm achieved better real-world latency or energy performance.
- ‡ The general ping-pong indicator and strict NTN ping-pong indicator are different metrics and should be interpreted separately.
- § Management energy is a model-derived estimate based on the configured current, voltage, and timing assumptions. It is not measured total device energy consumption.

### Interpretation of This Run

- The reactive strategy produced the lowest modeled packet loss rate: **12.50%**, compared with 14.38% for Proactive Linear and 15.12% for Proactive Holt.
- The proactive strategies produced slightly higher modeled availability: **89.62%** and **89.68%**, compared with 88.41% for the reactive strategy.
- Proactive Holt had the lowest value of the strict NTN ping-pong indicator in this run. The general ping-pong indicator gives a different comparison, so the two indicators should be reported separately.
- Proactive Holt had the lowest modeled management-energy estimate. This result depends on the assumed handover delays and current values and is not a measured energy saving.
- No single strategy dominates all evaluated metrics.

### Statistical Comparison

The code also performs paired comparisons between strategies using:

- Paired bootstrap confidence intervals (500 resamples).
- Paired Student's t-tests.
- Paired Wilcoxon signed-rank tests.
- Holm-Bonferroni correction for multiple comparisons.

The printed `0.0000` p-values are rounded display values, not literal zero probabilities. Statistical significance within this simulation does not remove the limitations of the underlying modeling assumptions.

## Generated Figures

The script generates four figures in the `figuras/` directory.

### 1. Main Metric Comparison

![Main metric comparison](figuras/fig1_comparacion.png)

### 2. Handover Latency CDF

![Handover latency CDF](figuras/fig2_cdf_latencia.png)

### 3. Packet Loss by Traffic Priority

![Packet loss by traffic priority](figuras/fig3_plr_prioridad.png)

### 4. Network State Distribution

![Network state distribution](figuras/fig4_estados.png)

The latency CDF is based on handover latency values sampled from the method-specific ranges configured in the simulation.

## Requirements

- Python 3
- NumPy
- Pandas
- Matplotlib
- SciPy

Install the dependencies with:

```bash
pip install -r requirements.txt
```

## Run the Simulation

From the repository root:

```bash
python src/adaptive_handover_simulation.py
```

The script runs the configured simulation, prints the metric summaries and paired statistical comparisons, saves the realization data under `resultados_dev/`, and generates the four figures under `figuras/`.

The current configuration runs one satellite-count scenario (N = 20) with 20 paired realizations. Other scenarios can be explored by changing the configuration parameters in the source code.

## Limitations and Future Work

This project is a simulation and development study. It has not yet been deployed on an ESP32, Raspberry Pi, PLC, cellular modem, or satellite terminal.

### Current Limitations

- Synthetic terrestrial RSSI traces and outage events rather than field measurements.
- Simplified LEO orbital geometry rather than real satellite ephemerides or TLE/SGP4 propagation.
- A single configured 20-satellite scenario in the reported run.
- Handover latency ranges assigned by strategy rather than measured from real network transitions.
- An energy estimate based on assumed currents, voltage, and timing rather than measured device power.
- Terrestrial soft packet loss disabled by the zero configured margin.

### Potential Future Work

1. Validate the channel model using measured cellular RSSI, packet-loss, and outage traces.
2. Evaluate multiple constellation sizes, orbital configurations, and observer locations.
3. Replace assumed handover delays with measurements from real network equipment.
4. Improve the energy model using measured modem and gateway power consumption.
5. Extract the runtime decision logic from the simulation and implement a lightweight controller on a Linux IoT gateway, such as a Raspberry Pi.
6. Integrate real terrestrial and satellite modem interfaces and test network routing, reconnection, and session continuity.

## Repository Structure

```text
adaptive-handover-terrestrial-leo-iot/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── src/
│   └── adaptive_handover_simulation.py
│
└── figuras/
    ├── fig1_comparacion.png
    ├── fig2_cdf_latencia.png
    ├── fig3_plr_prioridad.png
    └── fig4_estados.png
```

When the script is executed, it also creates a local `resultados_dev/` directory containing the serialized realization data (`n20_dev.pkl`). This generated pickle file is excluded by the supplied `.gitignore`; it can be shared separately if needed.

## Author

**Moisés Gallardo**  
Universidad Mayor, Chile

Simulation project focused on adaptive connectivity management for remote IoT networks using terrestrial and LEO satellite links.
