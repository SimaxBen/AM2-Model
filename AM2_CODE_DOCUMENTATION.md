# AM2 Model — Code Structure & Complete Formula Documentation

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Code Structure](#2-code-structure)
3. [Data Flow Pipeline](#3-data-flow-pipeline)
4. [Input Data — Before the Model](#4-input-data--before-the-model)
5. [AM2 Model Core — All Internal Formulas](#5-am2-model-core--all-internal-formulas)
6. [Output Data — After the Model](#6-output-data--after-the-model)
7. [Performance Metrics (Post-Processing)](#7-performance-metrics-post-processing)
8. [Parameters Reference Table](#8-parameters-reference-table)

---

## 1. Project Overview

This project simulates **anaerobic digestion** using the **AM2 model** (Anaerobic Digestion Model 2, based on Donoso-Bravo et al. 2015). The goal is to predict **biogas and methane (CH₄) production** from a reactor fed with organic waste, using daily weight input data from a CSV file.

The reactor modeled has a volume of **7,650,000 L (7,650 m³)**.

---

## 2. Code Structure

```
AM2-Model/
│
├── main.py                   # Entry point — runs the full simulation pipeline
├── am2_model.py              # Core AM2 model (ODE system, biogas calculation)
├── data_processor.py         # Data loading, weight→S0_in conversion, results saving
├── visualizer.py             # Plotting & comparison charts
├── AM2_CODE_DOCUMENTATION.md # This documentation file
├── README.md                 # Project readme
├── requirements.txt          # Python dependencies
│
├── input/
│   └── weight_sum_results_export.csv   # Daily weight + measured production data
│
└── output/                   # Simulation results, plots, optimized parameters
```

### File Roles

| File | Role |
|---|---|
| `main.py` | Orchestrates the full simulation: load data → smooth → configure params → simulate → compare → save |
| `am2_model.py` | Defines the `AM2Model` class: ODE equations, biogas calculation, time-series simulation |
| `data_processor.py` | Defines `DataProcessor`: loads CSV, converts weight to S0_in, saves results |
| `visualizer.py` | Defines `ResultsVisualizer`: generates comparison plots, error analysis, correlation charts |

### Dependencies Between Files

```
main.py
 ├── am2_model.py      (AM2Model)
 ├── data_processor.py  (DataProcessor)
 └── visualizer.py      (ResultsVisualizer)
```

All four files only depend on standard Python libraries: `numpy`, `pandas`, `scipy`, `matplotlib`, `seaborn`.

---

## 3. Data Flow Pipeline

```
┌─────────────────────────────────────────────────────────────────────┐
│                        INPUT (CSV file)                             │
│   weight_sum_results_export.csv                                     │
│   Columns: day, Weight_Sum (kg), Production (Nm³/h), RM            │
└────────────────────────┬────────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────────┐
│                   PRE-PROCESSING (data_processor.py + main.py)      │
│   1. Load & clean CSV data                                          │
│   2. Smoothing: 3-day rolling average on Weight_Sum                 │
│   3. Convert weight (kg) → S0_in (g COD/L)                         │
│      Formula: S0_in = (Weight_kg × 1000) / Q                       │
│      where Q = V × D                                                │
└────────────────────────┬────────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────────┐
│                   AM2 MODEL (am2_model.py)                          │
│   6 state variables: S0, S1, S2, X1, X2, IC                        │
│   3 reaction rates: r_H (hydrolysis), r_1 (acidogenesis),          │
│                     r_2 (methanogenesis with inhibition)            │
│   ODE integration via scipy.integrate.odeint                        │
│   Biogas calculation from methanogenesis rate                       │
└────────────────────────┬────────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────────┐
│                   POST-PROCESSING (main.py + visualizer.py)         │
│   1. Empirical scaling: scale = measured_mean / predicted_mean      │
│   2. Error metrics: RMSE, MAE, MAPE, R²                            │
│   3. Comparison DataFrame: measured vs predicted                    │
│   4. Plots: time-series, correlation, error analysis, states        │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 4. Input Data — Before the Model

### 4.1 Raw Input File

File: `input/weight_sum_results_export.csv`

| Column | Unit | Description |
|---|---|---|
| `day` | date (YYYY-MM-DD) | Date of the measurement |
| `Weight_Sum` | kg | Total weight of organic matter fed to the reactor that day |
| `Production` | Nm³/h | Measured biogas production (ground truth for comparison) |
| `RM` | dimensionless | Ratio: Production / Weight_Sum (operational metric) |

### 4.2 Pre-Processing Formulas

#### 4.2.1 Input Smoothing (3-day rolling average)

Applied in `main.py` to account for reactor buffering effects:

$$\text{Weight\_Smoothed}(t) = \frac{1}{3} \sum_{i=-1}^{1} \text{Weight\_Sum}(t + i)$$

This is a centered rolling window with `min_periods=1` (so edge values still get computed).

#### 4.2.2 Weight to S0_in Conversion

The key formula that converts raw weight input (kg) into the model's inlet substrate concentration $S_{0,\text{in}}$ (g COD/L):

$$S_{0,\text{in}} = \frac{\text{Weight}_{\text{kg}} \times 1000}{Q}$$

Where:
- $\text{Weight}_{\text{kg}}$ = daily weight of organic matter fed (kg)
- The factor $1000$ converts kg to grams
- $Q$ = volumetric flow rate (L/d)

#### 4.2.3 Flow Rate Calculation

$$Q = V \times D$$

Where:
- $V = 7{,}650{,}000$ L (reactor volume)
- $D = 0.1$ d⁻¹ (dilution rate, corresponding to HRT = 10 days)
- $Q = 765{,}000$ L/d

So the conversion becomes:

$$S_{0,\text{in}} = \frac{\text{Weight}_{\text{kg}} \times 1000}{765{,}000}$$

A minimum threshold of $S_{0,\text{in}} \geq 0.001$ g COD/L is enforced.

### 4.3 Enhanced Parameter Scaling (in main.py)

Before simulation, the default AM2 parameters are scaled by a factor of **5×** (identified via diagnostic analysis):

$$p_{\text{enhanced}} = p_{\text{default}} \times 5.0$$

This applies to: $k_H$, $\mu_{m1}$, $Y_{X1}$ (capped at 0.3), $\mu_{m2}$, $Y_{X2}$ (capped at 0.95).

---

## 5. AM2 Model Core — All Internal Formulas

### 5.1 State Variables

The AM2 model tracks **6 state variables** inside the reactor:

| Variable | Symbol | Unit | Description |
|---|---|---|---|
| Complex substrate | $S_0$ | g COD/L | Particulate organic matter (to be hydrolyzed) |
| Soluble substrate | $S_1$ | g COD/L | Dissolved organic matter (sugars, amino acids) |
| Volatile fatty acids | $S_2$ | g COD/L | VFAs (acetic acid, propionic acid, etc.) |
| Acidogenic biomass | $X_1$ | g COD/L | Bacteria performing acidogenesis |
| Methanogenic biomass | $X_2$ | g COD/L | Archaea performing methanogenesis |
| Inorganic carbon | $IC$ | mol C/L | Dissolved CO₂ / bicarbonate pool |

Default initial values: $S_0 = 50$, $S_1 = 5$, $S_2 = 2$, $X_1 = 1$, $X_2 = 1$, $IC = 0.1$

### 5.2 Reaction Rates

#### 5.2.1 Hydrolysis Rate ($r_H$)

Monod-type kinetics for the breakdown of complex substrate $S_0$ into soluble substrate $S_1$, catalyzed by acidogenic biomass $X_1$:

$$r_H = k_H \cdot \frac{S_0}{K_X + S_0} \cdot X_1$$

Where:
- $k_H$ = hydrolysis rate constant (d⁻¹)
- $K_X$ = half-saturation constant for hydrolysis (g COD/L)

#### 5.2.2 Acidogenesis Rate ($r_1$)

Monod kinetics for the conversion of soluble substrate $S_1$ into volatile fatty acids $S_2$ by acidogenic bacteria $X_1$:

$$r_1 = \mu_{m1} \cdot \frac{S_1}{K_{S1} + S_1} \cdot X_1$$

Where:
- $\mu_{m1}$ = maximum specific growth rate of acidogens (d⁻¹)
- $K_{S1}$ = half-saturation constant for $S_1$ (g COD/L)

#### 5.2.3 Methanogenesis Rate ($r_2$) — with Haldane inhibition

Haldane-type kinetics for the conversion of VFAs ($S_2$) into methane by methanogenic archaea $X_2$. Includes **substrate inhibition** (high VFA concentrations inhibit methanogens):

$$r_2 = \mu_{m2} \cdot \frac{S_2}{K_{S2} + S_2} \cdot \frac{K_I}{K_I + S_2} \cdot X_2$$

Where:
- $\mu_{m2}$ = maximum specific growth rate of methanogens (d⁻¹)
- $K_{S2}$ = half-saturation constant for $S_2$ (g COD/L)
- $K_I$ = inhibition constant (g COD/L) — higher $K_I$ means less inhibition

The term $\frac{K_I}{K_I + S_2}$ reduces the growth rate when $S_2$ accumulates (VFA inhibition).

### 5.3 Ordinary Differential Equations (ODE System)

The 6 ODEs describe how each state variable changes over time:

#### 5.3.1 Complex Substrate ($S_0$)

$$\frac{dS_0}{dt} = D \cdot (S_{0,\text{in}} - S_0) - r_H$$

Inlet loading minus dilution, minus consumption by hydrolysis.

#### 5.3.2 Soluble Substrate ($S_1$)

$$\frac{dS_1}{dt} = -D \cdot S_1 + r_H - r_1$$

Produced by hydrolysis, consumed by acidogenesis, washed out by dilution.

#### 5.3.3 Volatile Fatty Acids ($S_2$)

$$\frac{dS_2}{dt} = -D \cdot S_2 + r_1 - r_2$$

Produced by acidogenesis, consumed by methanogenesis, washed out by dilution.

#### 5.3.4 Acidogenic Biomass ($X_1$)

$$\frac{dX_1}{dt} = -D \cdot X_1 + Y_{X1} \cdot r_1$$

Growth proportional to acidogenesis, washed out by dilution.

#### 5.3.5 Methanogenic Biomass ($X_2$)

$$\frac{dX_2}{dt} = -D \cdot X_2 + Y_{X2} \cdot r_2$$

Growth proportional to methanogenesis, washed out by dilution.

#### 5.3.6 Inorganic Carbon ($IC$)

$$\frac{dIC}{dt} = -D \cdot IC + f_{IC,S1} \cdot r_1 + f_{IC,S2} \cdot r_2$$

CO₂ produced by both acidogenesis and methanogenesis, washed out by dilution.

### 5.4 Numerical Integration

The ODE system is solved using `scipy.integrate.odeint` (LSODA method). Each simulation step:

1. Time span is converted from hours to days: $\Delta t_{\text{days}} = \Delta t_{\text{hours}} / 24$
2. The ODE is integrated over $[0, \Delta t_{\text{days}}]$
3. Negative state values are clipped to $10^{-6}$ (physical constraint)

---

## 6. Output Data — After the Model

### 6.1 Biogas Production Formulas

These formulas are applied **after** each ODE integration step to compute gas production from the current reactor state.

#### 6.1.1 Methanogenesis Rate (hourly)

The daily rate $r_2$ is converted to an hourly rate for gas production:

$$r_M = \frac{\mu_{m2}}{24} \cdot \frac{S_2}{K_{S2} + S_2} \cdot \frac{K_I}{K_I + S_2} \cdot X_2$$

Note: Division by 24 converts from per-day to per-hour.

#### 6.1.2 Methane Flow Rate ($Q_{CH_4}$)

$$Q_{CH_4} = r_M \times V \times C_{CH_4}$$

Where:
- $r_M$ = methanogenesis rate (g COD/L/h)
- $V = 7{,}650{,}000$ L (reactor volume)
- $C_{CH_4} = 0.00035$ (conversion factor: g COD/L/h → Nm³/h)

#### 6.1.3 CO₂ Flow Rate ($Q_{CO_2}$)

$$Q_{CO_2} = IC \times V \times C_{CO_2} \times 0.1$$

Where:
- $IC$ = inorganic carbon concentration (mol C/L)
- $C_{CO_2} = \frac{22.4}{1000} = 0.0224$ (conversion: mol/L → Nm³/L at STP)
- $0.1$ = fraction of IC released as CO₂ gas (10%)

#### 6.1.4 Total Biogas Flow

$$Q_{\text{biogas}} = Q_{CH_4} + Q_{CO_2}$$

#### 6.1.5 Methane Percentage

$$\%CH_4 = \frac{Q_{CH_4}}{Q_{\text{biogas}}} \times 100$$

### 6.2 Empirical Hybrid Scaling (Post-Model Correction)

Applied in `main.py` after simulation to calibrate the predicted production to match the measured mean:

$$\text{scale} = \frac{\overline{\text{Production}}_{\text{measured}}}{\overline{Q_{\text{biogas}}}_{\text{predicted}}}$$

$$Q_{\text{biogas,hybrid}} = Q_{\text{biogas}} \times \text{scale}$$

This scaling factor corrects systematic bias between the model output and real measurements.

### 6.3 Output DataFrame Columns

The final comparison DataFrame saved to CSV contains:

| Column | Unit | Description |
|---|---|---|
| `date` | date | Simulation date |
| `weight_kg` | kg | Original weight input |
| `weight_smoothed_kg` | kg | Smoothed weight (3-day window) |
| `measured_production` | Nm³/h | Ground truth biogas production |
| `measured_rm` | — | Measured RM ratio |
| `s0_in_calculated` | g COD/L | S0_in from original weight |
| `s0_in_enhanced` | g COD/L | S0_in from smoothed weight |
| `am2_biogas_total` | Nm³/h | AM2 predicted biogas (after hybrid scaling) |
| `am2_ch4_flow` | Nm³/h | AM2 predicted CH₄ flow (after hybrid scaling) |
| `am2_ch4_percent` | % | CH₄ content in biogas |
| `am2_s0` | g COD/L | Complex substrate concentration |
| `am2_s1` | g COD/L | Soluble substrate concentration |
| `am2_s2` | g COD/L | VFA concentration |
| `am2_x1` | g COD/L | Acidogenic biomass concentration |
| `am2_x2` | g COD/L | Methanogenic biomass concentration |
| `production_error_abs` | Nm³/h | Absolute error |
| `production_error_rel` | % | Relative error |

---

## 7. Performance Metrics (Post-Processing)

These metrics are computed to evaluate model accuracy:

### 7.1 Root Mean Square Error (RMSE)

$$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} \left( \hat{y}_i - y_i \right)^2}$$

### 7.2 Mean Absolute Error (MAE)

$$\text{MAE} = \frac{1}{N} \sum_{i=1}^{N} \left| \hat{y}_i - y_i \right|$$

### 7.3 Mean Absolute Percentage Error (MAPE)

$$\text{MAPE} = \frac{100}{N} \sum_{i=1}^{N} \left| \frac{\hat{y}_i - y_i}{y_i} \right|$$

### 7.4 Coefficient of Determination ($R^2$)

$$R^2 = \left( \frac{\text{Cov}(\hat{y}, y)}{\sigma_{\hat{y}} \cdot \sigma_y} \right)^2$$

(Computed as the square of the Pearson correlation coefficient.)

### 7.5 Bias

$$\text{Bias} = \overline{\hat{y}} - \overline{y}$$

Where $\hat{y}$ = predicted values, $y$ = measured values, $N$ = number of data points.

---

## 8. Parameters Reference Table

### 8.1 Kinetic Parameters

| Parameter | Symbol | Default Value | Unit | Description |
|---|---|---|---|---|
| Hydrolysis rate | $k_H$ | 2.524 | d⁻¹ | Rate of complex substrate breakdown |
| Hydrolysis half-saturation | $K_X$ | 1.748 | g COD/L | Substrate concentration at half-max hydrolysis rate |
| Max growth rate (acidogens) | $\mu_{m1}$ | 5.0 | d⁻¹ | Maximum specific growth rate of acidogenic bacteria |
| Half-saturation S1 | $K_{S1}$ | 0.756 | g COD/L | S1 concentration at half-max acidogenesis |
| Yield (acidogens) | $Y_{X1}$ | 0.144 | g COD/g COD | Biomass produced per substrate consumed (acidogenesis) |
| Max growth rate (methanogens) | $\mu_{m2}$ | 3.0 | d⁻¹ | Maximum specific growth rate of methanogenic archaea |
| Half-saturation S2 | $K_{S2}$ | 0.1 | g COD/L | S2 concentration at half-max methanogenesis |
| Inhibition constant | $K_I$ | 12.645 | g COD/L | VFA concentration causing significant inhibition |
| Yield (methanogens) | $Y_{X2}$ | 0.8 | g COD/g COD | Biomass produced per substrate consumed (methanogenesis) |
| IC fraction from S1 | $f_{IC,S1}$ | 0.0001 | mol C/g COD | Inorganic carbon released per unit of acidogenesis |
| IC fraction from S2 | $f_{IC,S2}$ | 0.001 | mol C/g COD | Inorganic carbon released per unit of methanogenesis |

### 8.2 Operational Parameters

| Parameter | Symbol | Default Value | Unit | Description |
|---|---|---|---|---|
| Reactor volume | $V$ | 7,650,000 | L | Total liquid volume of the anaerobic reactor |
| Hydraulic retention time | $HRT$ | 10.0 | d | Average time liquid stays in the reactor |
| Dilution rate | $D$ | 0.1 | d⁻¹ | $D = 1 / HRT$ |
| Flow rate | $Q$ | 765,000 | L/d | $Q = V \times D$ |

### 8.3 Conversion Constants

| Constant | Value | Unit | Description |
|---|---|---|---|
| CH₄ conversion | 0.00035 | Nm³/(g COD) | Converts methanogenesis rate to methane volume |
| IC to CO₂ | 0.0224 | Nm³/mol | Converts moles of inorganic carbon to gas volume at STP |
| CO₂ release fraction | 0.1 (10%) | — | Fraction of dissolved IC released as CO₂ gas |

---

## Summary Diagram

```
 Weight (kg)                                          Biogas (Nm³/h)
     │                                                      ▲
     ▼                                                      │
 ┌───────────┐    ┌──────────────────────────────┐    ┌─────────────┐
 │ Smoothing  │───▶│         AM2 MODEL             │───▶│ Gas Calc    │
 │ (3-day avg)│    │                              │    │ CH₄ + CO₂   │
 └───────────┘    │  S0 ──hydrolysis──▶ S1        │    └──────┬──────┘
     │            │  S1 ──acidogenesis─▶ S2        │           │
     ▼            │  S2 ──methanogenesis─▶ CH₄     │           ▼
 ┌───────────┐    │  X1 (acidogenic bacteria)      │    ┌─────────────┐
 │ S0_in =   │───▶│  X2 (methanogenic archaea)    │    │ Hybrid      │
 │ W×1000/Q  │    │  IC (inorganic carbon pool)   │    │ Scaling     │
 └───────────┘    └──────────────────────────────┘    └──────┬──────┘
                                                             │
                                                             ▼
                                                      Predicted
                                                      Production
                                                       (Nm³/h)
```
