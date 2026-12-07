# Data-driven ROM for Groundwater Pressure in Heterogeneous Soil

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FedericoDellaVittoria/Data-driven-ROM-for-groundwater-pressure-in-heterogeneous-soil/blob/main/notebooks/Assignment2_ex1.ipynb)

Two data-driven reduced order models, **POD-NN** and **DL-ROM**, are trained on finite element simulations of the groundwater pressure in a heterogeneous soil. They are compared on the test set, and the better one is used as a real-time surrogate to study the maximum thickness of the aquifer.

## The problem

The pressure field $u(x, z)$ in a vertical slice of soil $\Omega$ solves a Darcy-type equation:

$$-\nabla\cdot\left(a_{\boldsymbol{\mu}}\nabla u\right) = 0 \quad \text{in } \Omega, \qquad a_{\boldsymbol{\mu}}(x, z) = e^{\gamma(1 - z)}\left[1 + \sin(\alpha x)\cos^2(\beta z)\right]$$

The boundary conditions are:
- **Top boundary:** $u = 1$.
- **Bottom boundary:** $u = 1 - z$.
- **Remaining boundary:** no-flux, $\nabla u\cdot\mathbf{n} = 0$.

The porosity coefficient $a_{\boldsymbol{\mu}}$ models the heterogeneity of the soil through three parameters, $\boldsymbol{\mu} = [\gamma,\ \alpha,\ \beta]$

The aquifer is the region where the pressure satisfies $0.7 \le u \le 0.85$. Its maximum thickness $T_{max}$ is the largest vertical extent of that region.

## Why a data-driven ROM

Only a dataset of precomputed FE solutions is available, not the FE operators. On top of that, the coefficient $a_{\boldsymbol{\mu}}$ depends non-affinely on the parameters. An intrusive POD-Galerkin ROM is therefore not practical here. Non-intrusive ROMs instead learn the map $\boldsymbol{\mu} \mapsto u_{\boldsymbol{\mu}}$ directly from the data:
- **POD-NN:** a neural network predicts the coefficients of a POD basis.
- **DL-ROM:** a neural network predicts the latent coordinates of an autoencoder.

## What the notebook does

1. **Data.**
   - The mesh and the dataset are downloaded automatically.
   - The dataset holds 200 simulations with uniformly sampled parameters. Each one is a P1 FE solution with $N_h = 1577$ DOFs.
   - The data are split into 150 simulations for training/validation and 50 for testing.
2. **Reduced dimension.** The SVD of the training snapshots shows how much energy is lost when the basis is truncated. With 15 modes the loss is about 0.67%, so the reduced dimension is set to $n = 15$ for both ROMs.
3. **DL-ROM.**
   - Autoencoder: 1577 → 50 → **15** → 50 → 100 → 1577.
   - Network $\phi_{DL}$ maps the parameters to the latent coordinates: 3 → 50 → 200 → 200 → 80 → 15, with GELU activations.
4. **POD-NN.**
   - POD basis made of the first 15 left singular vectors.
   - Network $\phi_{POD}$ maps the parameters to the POD coefficients: 3 → 50 → 100 → 200 → 100 → 50 → 15, with GELU activations.
5. **Model selection.** Both ROMs are evaluated with the average relative $L^2$ error on the test set. POD-NN is selected for three reasons:
   - the singular values decay quickly;
   - the POD basis already captures the solutions very well;
   - for a 3-parameter elliptic problem, the POD coefficients are smoother functions of $(\gamma, \alpha, \beta)$ than the autoencoder's latent coordinates.
6. **Inference time.** One ROM query is timed against the cost of one FOM simulation (≈ 0.1 s).
7. **Aquifer analysis.**
   - A function returns the ROM approximation of $T_{max}(u_{\boldsymbol{\mu}})$ for any $\boldsymbol{\mu}$.
   - The map $\beta \mapsto T_{max}$ is evaluated on 121 values of $\beta \in [4, 16]$, with $\gamma_0 = 10$ and $\alpha_0 = 8.2$.
   - The aquifer profile is plotted for the $\beta$ that gives the widest aquifer.

The training code is kept in the notebook as commented cells. The trained networks are stored in `models/`, so the notebook runs from start to finish without training.

## Repository structure
- models/ - it contains the trained NNs (i.e. autoencoder.npz, phi_dl.npz, phi_pod.npz)
- notebooks/Assignment2_ex1.ipynb - Complete implementation (Google Colab)

**Main dependencies:**
- Python
- dlroms
- PyTorch
- FEniCS (legacy)
- NumPy, SciPy, Matplotlib
- gdown

## Author

Federico Della Vittoria
