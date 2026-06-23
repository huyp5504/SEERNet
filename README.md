# SEERNet

Reference implementation of **SEERNet** (Single-Event-Effect Rate surrogate
Network), the physics-constrained neural-network surrogate described in the
paper *"Prediction of Single-Event Effects in Spacecraft Based on a
Physics-Constrained Neural-Network Surrogate"*.

SEERNet maps incident proton/heavy-ion differential energy spectra together
with shielding and device cross-section parameters directly to spacecraft
single-event-effect (SEE) rates, while a physics-constrained loss keeps the
network's intermediate predictions consistent with the analytical operators of
the SEE evaluation chain (Weibull cross sections, the energy-to-LET
transformation, and the rate convolution integral).



## Files

| file | content |
|------|---------|
| `config.py`   | all model and training settings (no command-line arguments) |
| `model.py`    | the `SEERNet` network: multi-scale 1-D CNN spectrum encoder, MLP parameter encoder, fusion trunk, and five output heads |
| `losses.py`   | the physics-constrained loss `L_total = L_data + w_weibull·L_weibull + w_let·L_let + w_rate·L_rate` |
| `data.py`     | dataset reader for the `RUN_*` sample folders |
| `train.py`    | training entry point |
| `evaluate.py` | evaluation entry point (log10 RMSE and R² per SEE rate) |

## Method (mapping to the paper)

* **Network architecture.** `model.py` implements the three components of the
  paper: an *Environmental Feature Extraction Network* (a multi-scale 1-D CNN
  over the 94 incident spectra), a *Physical Parameter Encoder Network* (an MLP
  over the nine shielding/device parameters), feature fusion by concatenation,
  and a multi-head decoder producing the shielded spectra, the LET spectrum,
  the proton and heavy-ion cross sections, and the four SEE rates.
* **Loss.** `losses.py` implements the data-fidelity term (weighted log-scale
  MSE) plus the three differentiable operator-consistency penalties:
  - `L_weibull` ties the predicted cross sections to the analytic Weibull curve
    defined by the input device parameters;
  - `L_let` enforces the flux-conserving energy-to-LET variable transformation
    on the predicted shielded heavy-ion spectra;
  - `L_rate` requires the predicted rates to equal the trapezoidal convolution
    of the predicted cross sections with the predicted shielded spectra.
* **Training.** Adam optimizer, learning rate 1e-3, batch size 64, up to 500
  epochs, with a 6 : 2 : 2 train / validation / test split (see `config.py`,
  cf. Table 3).

## Dataset format

The dataset is **not** included here (see the Data Availability statement in
the paper). It is a directory of `RUN_*` sample folders, each with:

```
RUN_<id>/
  INPUT/
    HIShieldInput.txt        equivalent shielding thickness
    FitProtonInput.txt       proton    Weibull parameters
    FitHeavyIonInput.txt     heavy-ion Weibull parameters
  OUTPUT/
    FLUXPT.txt, FLUXPC.txt, FLUX1.txt .. FLUX92.txt     incident differential spectra  (inputs)
    SFLUXPT.txt, SFLUXPC.txt, SFLUX1.txt .. SFLUX92.txt shielded spectra               (labels)
    SLET.txt, SIGMAPO.txt, SIGMAHIO.txt, SEERATE.txt    LET spectrum, cross sections, SEE rates (labels)
```

## Usage

```bash
pip install -r requirements.txt

# place the dataset under ./dataset  (a folder of RUN_* directories)
python train.py        # trains and writes seernet.pt
python evaluate.py     # evaluates seernet.pt on the held-out test split
```
