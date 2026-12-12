# FM-FieldONet for cylinder flow

This example covers the FM-FieldONet experiment on two-dimensional cylinder flow at Re = 3,900 in Fig. 5 of *Safeguarding China's post-harvest grain security with predictive field intelligence*. Its scope is one model and one simulation.

## Run the example

Use Python 3.10. In a fresh environment on Linux, run

```bash
python -m pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python run.py
```

The example runs offline after installation. It trains from scratch for 10 epochs, uses 64 physics points per update and evaluates 128 query locations. It prints reconstruction and forecast MAE and relative L2 error (RL2). These short-run scores are for testing the code. The paper reports longer runs on the full query grid.

## Full cylinder run

With a CUDA build of PyTorch and sufficient GPU memory, run

```bash
python run.py --full --device cuda --seed 43
```

The paper used seeds 43–46. Each full run uses 20,000 physics points per update and up to 50,000 epochs. The lowest historical query MAE selects the model, with early stopping after 20 checks without improvement. All 39,964 non-sensor locations enter evaluation. Overall RL2 averages the separate relative L2 errors for u, v and p. Training is computationally intensive and results vary across devices and library versions.

## Model and data

- `model.py` encodes velocity and pressure histories from 36 sensors over 80 snapshots. For each query (x, y, t) it predicts two velocity components and pressure.
- `run.py` fits this model to the sensor histories and 20 steps of frozen Chronos-2 forecasts. Forecast targets carry half the weight of historical observations. The Navier–Stokes residual covers both time windows.
- `data/cylinder.npz` contains the sensor and query split of the [PINN-MPI cylinder simulation](https://github.com/Shengfeng233/PINN-MPI/blob/6d48bae1e991c4b9ccf97c427e141a20c40bad59/CFD_data/cylinder_Re3900_ke_all_100snaps.mat). The model and grid are specific to this trajectory.
- `data/cylinder_chronos.npz` contains the frozen forecasts used for training. Only the 80 historical steps enter Chronos-2. No trained weights or industrial records are included.

To recompute the forecasts, install the optional dependencies and supply a local model directory or the model ID below. The model ID requires a download on first use.

```bash
python -m pip install chronos-forecasting==2.2.2 transformers==4.48.3 'accelerate>=1.0,<2' pandas==2.2.3
python run.py --chronos-model amazon/chronos-2
```

The software uses the [MIT License](LICENSE). See the notices for [FieldONet](LICENSE-FieldONet) and [PINN-MPI](data/LICENSE-PINN-MPI).
