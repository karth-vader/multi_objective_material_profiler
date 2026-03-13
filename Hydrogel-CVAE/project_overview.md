# 🧬 Multi-Objective Material Profiler (Hydrogel-CVAE)

## 📖 What This Code Does
This repository implements a **Physics-Informed Conditional Variational Autoencoder (C-VAE)** for the **inverse design** of injectable bio-electronics. Instead of doing "trial and error" chemistry in a lab, you supply the AI with specific macroscopic physical targets, and it works backwards to hallucinate the exact chemical blueprints (monomers) needed to synthesize that material.

### The Specific Bio-Electronic Targets (Gao Lab Benchmarks)
We are explicitly forcing the neural network to learn and target five critical properties (Property Vector $[C, E, T_g, Tox, Deg]$):
1. **Elastic Modulus (< 100 kPa)**: Modulus measures the "stretchiness" or "squishiness" of a material. Human organs (like the heart or brain) have a modulus between 10-100 kPa. We train the AI to only design ultra-soft hydrogels.
2. **Conductivity (> 10 S/m)**: Measured in Siemens per meter, this represents how well electricity flows through the material. To track heartbeats or stimulate neurons, the material must carry an electrical charge.
3. **Safety (Low Toxicity)**: Validated against the DeepChem Tox21 dataset.
4. **Degradability & Glass Transition ($T_g$)**: Additional thermomechanical property targets.

### What sets this apart (The Niche)?
Most standard chemical AI models use normal graph networks or standard transformers that struggle to understand the *macroscopic physical properties* of long polymer chains (like how electricity flows through them or how they bend).
1.  **Fourier Neural Operator (FNO)**: This code uses an FNO layer inside the AI's "brain" (the latent space). FNOs evaluate the *global frequencies* and long-range correlations of the polymer sequence, making it exceptionally good at predicting conductive pathways and elasticity.
2.  **Multi-Head Decoder & Uncertainty Weighting**: The AI features a Multi-Head Decoder predicting a 5-dimensional property vector right alongside the chemical strings. It uses Kendall et al.'s *Uncertainty Weighting* to dynamically balance physical constraints (like Modulus, which can be massive) against biological constraints (like Toxicity, which are bounded 0-1), ensuring the AI doesn't sacrifice safety for physics!
3.  **Tox21 Transfer Learning**: We utilize DeepChem's Tox21 architecture as a biological surrogate framework to ensure generated sequences aren't highly cytotoxic.
4.  **100% Valid Chemistry guarantees**: By forcing the generator to map strictly to *Group SELFIES* elements, we guarantee the models have valid chemistry. Outputs are plotted automatically on a **Radar (Spider) Plot**, visualizing the generative trade-offs between Softness, Conductivity, and Safety.

## ⚠️ Current Limitations
*   **Data Scarcity**: Currently, the code defaults to a synthetically generated dataset if the HuggingFace `polymer-lab` datasets (`OPoly26` / `OMG`) are private or unavailable. The proxy dataset is robust enough to prove the pipeline works without crashing, but the generative outputs will be nonsense until it is trained on massive datasets.
*   **Computational Expense**: The `model_v1.py` FNO layer calculates Fast-Fourier Transforms (`torch.fft.rfft`) over the batch. If scaled up to massive sequence lengths (e.g., sequences of 1000+ tokens) this can become memory-intensive.
*   **Surrogate Reliance**: The current validation script relies on a fast surrogate `DeepChem` model to predict conductivity. In reality, conductivity in hydrogels heavily depends on processing (e.g., how the gel is hydrated or 3D-printed), which standard 2D molecular fingerprints (`CircularFingerprint`) only approximate.

---

## 🗺️ Cheat Sheet (Where is Where?)

| File / Component | What it does | Key Functions to Modify |
| :--- | :--- | :--- |
| `data_processing.py` | Connects to HuggingFace, downloads data, tokenizes SMILES into perfectly valid SELFIES string tensors. | `load_stream_with_fallback()` (Change the dataset source here) |
| `model_v1.py` | The Core AI architecture containing the Encoders, Multi-Head Decoders, and the FNO math. | `prop_predictor`, `cvae_loss()` (Change Uncertainty Loss here) |
| `validation.py` | DeepChem regression wrapper utilizing Tox21 for bio-safety validation alongside physical parameter predicting. | `DeepChemValidator` |
| `run_pipeline.py` | The main execution script replacing notebooks. Connects to GPU, runs AI loop, and charts the Spider Plot. | The `Inverse Design` parameters at the very end |
| `generate_3d_structures.py` | Secondary script to mathematically fold the 1D SELFIES outputs into 3D Newtonian space using RDKit's MMFF94 force field. | |

---

## 🚀 Quick Start & Walkthrough Script
To quickly test and run the full pipeline locally, we've provided a fully automated python script that detects your GPU, streams the dataset, trains the model, and outputs the final chemical formulas:

```bash
# 1. Step into the correctly initialized environment
cd /Users/karthikeyakusuma/Library/CloudStorage/OneDrive-Personal/Desktop/STUFF/Future/Code/Caltech/Hydrogel-CVAE
source .venv/bin/activate

# 2. Run the Validation tests (Verifying the plumbing and RDKit logic works)
pytest test_suite.py -v -s

# 3. Fire up the end-to-end training and generation pipeline!
python3 run_pipeline.py

# -> The script will run for a few minutes. 
# -> View `inverse_design_outputs.csv` for your novel molecules!
# -> View `spider_plot.png` for a visualization of the Trade-offs!

# 4. Fold the outputs into 3D Physics!
python3 generate_3d_structures.py

# -> Open the generated `.pdb` files in PyMOL!
```
