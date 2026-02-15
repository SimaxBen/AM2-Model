# AM2 Model — Anaerobic Digestion Simulation

Simulation of anaerobic digestion using the **AM2 model** (Donoso-Bravo et al. 2015).  
Predicts **biogas and methane (CH₄) production** from daily organic waste weight input data.

## Quick Start

```bash
pip install -r requirements.txt
python main.py
```

## Project Structure

| File | Description |
|---|---|
| `main.py` | Entry point — runs the full simulation pipeline |
| `am2_model.py` | Core AM2 model (6 ODEs, 3 reaction rates, biogas calculation) |
| `data_processor.py` | CSV loading, weight→S0_in conversion, result export |
| `visualizer.py` | Comparison plots, error analysis, correlation charts |
| `input/weight_sum_results_export.csv` | Daily weight & measured production data |
| `output/` | Generated simulation results and plots |

## Documentation

See [AM2_CODE_DOCUMENTATION.md](AM2_CODE_DOCUMENTATION.md) for the full technical documentation including all formulas, inputs/outputs, and parameter tables.
