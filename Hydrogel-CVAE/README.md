# Hydrogel-CVAE: Inverse Design of Conducting Biocompatible Hydrogels for Neural Interfaces

**A physics-informed, multi-objective generative machine learning pipeline for the inverse design of soft bio-electronics.**

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Active%20Development-brightgreen)

## Overview

Designing soft, conducting, biocompatible hydrogels for neural interface applications requires simultaneously optimizing heavily constrained and often competing material properties. This pipeline utilizes a physics-informed generative machine learning approach to solve this multi-objective inverse design problem. By leveraging continuous latent space optimization, the model hallucinates structurally novel, mathematically valid polymer sequences that explicitly target macroscopic physical and biological endpoints.

## Where this came from

I built this in March 2026, the same month I joined the Yang / Baker Lab at UW Materials Science.

It comes out of the clinical side of my work rather than the materials side. I have been a per diem medical
assistant at the Evergreen Neuroscience Institute since February 2024, assisting 15+ neurologists across 200+
neurological examinations, and before this project I spent six months in the PEMP Lab in UW Psychiatry doing
stereotaxic viral injections and cranial implant surgeries on rats. The implant is where those two meet: I had
put electrodes into tissue and I had sat in on the appointments of people living with neurological disease, and
the material between the device and the tissue is the part nobody in either room was happy with.

**CHEM 532/432, Graduate Advanced Biochemistry** is what let me think about that as chemistry instead of as
engineering. Biocompatibility stops being a property a material either has or does not have, and becomes a
question about what the material does to the things around it.

What changed my approach was realising the properties fight each other. Conductivity, elastic modulus, glass
transition temperature, cytotoxicity and degradability are not five boxes to tick: making a hydrogel conduct
better usually makes it stiffer, and stiffer is worse for tissue. So optimising them one at a time is the wrong
shape of problem. That is why this pipeline does not have five separate objectives bolted together, and instead
uses Kendall uncertainty weighting to balance the gradients across all five at once, and searches a continuous
latent space rather than tuning a formulation.

### What I would still want to try

The places where I would reach for someone else's published work:

- a different generative architecture in place of the conditional VAE, on the same five property targets
- a published structure-property dataset or property predictor in place of my surrogates, especially for
  conductivity, where my model is the weakest
- a published search or optimisation method as the baseline my generator is measured against
- a different polymer representation in place of SELFIES

### Honest state

Everything here is computational. No hydrogel has been synthesised, and nothing has been measured on a bench or
in tissue. The model and its surrogates have only been trained on synthetic data: the public polymer dataset was not
available, so `data_processing.py` falls back to generated property values. The toxicity score is a stand-in fitted to
those synthetic values. Training it on Tox21 is planned, not done. It is not a cytotoxicity assay either, and
the generated 3D structures are model output rather than solved structures.

### What is actually wrong with it right now

This project has not failed in an interesting way yet, which is itself the problem with it. Unlike the other
things I have built, there is no mistake here I found and corrected, because there is nothing it has been
measured against hard enough to be caught by.

**The generator has no baseline.** This is the one that matters. I can say the model produces valid
SELFIES strings that hit the five property targets according to my own surrogates. I cannot say it does that
better than random sampling inside the same constraints, or better than Bayesian optimisation over the same
space, because I have not run either. `inverse_bo.py` is the file where that comparison would go and it is not
finished. Until it exists, "the model hallucinates structurally novel, mathematically valid polymer sequences"
describes what the code does, not evidence that the approach is worth using.

**The surrogates are grading their own homework.** Every property target is scored by a model I trained, so a
generated candidate that scores well has satisfied my predictors rather than reality. Conductivity is the
weakest of the five, and conductivity is the property the whole neural-interface motivation rests on. Nothing
has been checked against PolyInfo literature values.

**Five objectives is a claim about the trade-off, and I have not plotted the trade-off.** The argument for
Kendall uncertainty weighting is that the properties fight each other. Showing that would mean a Pareto front,
or at least showing that single-objective optimisation of conductivity makes modulus worse by a measurable
amount. I believe that is true from the literature and from how the training behaves, and I have not
demonstrated it in this repository.

### What I think comes out of this

The thing I care about is upstream of the model. I have put electrodes into rat brains and I have sat in on
appointments with people whose implants are failing them, and the material at that boundary is chosen by
picking a formulation and testing it. What I want is to state the five properties you need, including the ones
that conflict, and search for something that meets them, with the conflicts handled explicitly rather than by
compromise after the fact.

Whether a conditional VAE is the right instrument for that I genuinely do not know, and it is the part I would
most want someone to argue with me about. The framing is what I would defend. The architecture is what I
happened to be able to build in March 2026.

The honest next step is not a better generator. It is the baseline, and then one measured property from a
collaborator, on one generated candidate. A single real conductivity measurement would tell me more than
another objective would.

## Pipeline Architecture

The diagram is in [assets/architecture_diagram.html](assets/architecture_diagram.html) (download it to view).
*Full computational pipeline from SELFIES tokenization, through the FNO-bottlenecked C-VAE, to Bayesian optimization and multi-heuristic validation.*

## Key Technical Contributions

*   **FNO1d Bottleneck**: Replaces standard linear layers in the C-VAE latent space with a 1D Fourier Neural Operator (`torch.fft.rfft`), capturing the global frequency correlations essential for macroscopic polymer chain topology.
*   **Kendall Uncertainty Weighting**: Dynamically balances gradients across a heterogeneous 5-task property loss function (conductivity, elastic modulus, Tg, toxicity, degradability).
*   **SELFIES Tokenization**: Every generated string decodes to a valid molecular graph by construction. Valid does not mean synthesisable.
*   **DeepChem Surrogates**: One small regressor per property, including toxicity, trained on synthetic values for now. Transfer learning from Tox21 is planned.
*   **RDKit ETKDG + MMFF94 Workflow**: Mechanically folds 1D output configurations into 3D Newtonian coordinates for export as `.pdb` files.
*   **[Upcoming] Bayesian Optimization**: Replaces Gaussian random sampling with `BoTorch` multi-objective optimization (qNEHVI) for Pareto-optimal latent space interrogation.
*   **[Upcoming] GFN2-xTB Refinement**: Introduces semi-empirical quantum conformation generation paired with ALPB aqueous implicit solvation.

## Target Property Space

| Property | Target | Unit | Biological Relevance |
| :--- | :--- | :--- | :--- |
| **Conductivity** ($\sigma$) | > 10 | S/m | In the range of neural tissue ionic conductivity. |
| **Elastic Modulus** ($E$) | < 100 | kPa | Tissue-matched softness to mitigate foreign body response (FBR) and scarring. |
| **Glass Transition** ($T_g$) | < 37 | °C | Ensures the material maintains a pliable, hydrogel phase at human body temperature. |
| **Toxicity Score** | < 0.2 | Norm. | Chosen cytocompatibility threshold on the normalised surrogate score. |
| **Degradability** | 0.6 – 0.9 | Norm. | Target zone for controlled, safe bio-resorption timelines post-implantation. |

## Repository Structure

```text
Hydrogel-CVAE/
├── model_v1.py                 # Core C-VAE, FNO Bottleneck, Multi-Head Decoder
├── data_processing.py          # HuggingFace Streams, SELFIES Tokenization
├── validation.py               # DeepChem surrogates and Polymer Safety Heuristics
├── run_pipeline.py             # End-to-end training and inference execution
├── generate_3d_structures.py   # RDKit/xTB 3D molecular folding pipeline
├── inverse_bo.py               # upcoming: Bayesian Optimization over latent space
├── requirements.txt            # Environment dependencies
└── assets/                     # Architecture figures and generated data plots
```

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/karth-vader/multi_objective_material_profiler.git
cd multi_objective_material_profiler/Hydrogel-CVAE

# 2. Create a conda environment
conda create -n hydrogel_cvae python=3.10 -y
conda activate hydrogel_cvae

# 3. Install dependencies
pip install -r requirements.txt

# Note: The codebase automatically detects and accelerates tensors via Apple Silicon (MPS) or NVIDIA (CUDA).
```

## Usage

### 1. Training the Model
```bash
python run_pipeline.py --mode train --epochs 200
```

### 2. Inverse Design Generation
```bash
python run_pipeline.py --mode inverse --conductivity_min 10 --modulus_max 100
```

### 3. Fold to 3D Structures
```bash
python generate_3d_structures.py --input inverse_design_outputs.csv --output_dir structures/
```

## Example Outputs

![Radar Plot](spider_plot.png)
*Spider plot demonstrating the simultaneous multi-objective trade-offs (Conductivity vs. Softness vs. Safety) optimized during the generation phase.*

Sample 3D structures are in [3d_structures/](3d_structures/).
*Each is a computationally folded `.pdb` candidate generated via RDKit ETKDG and optimized prior to output.*

## Scientific Background & References

This implementation extends state-of-the-art methodology at the intersection of AI, material science, and bio-electronics. By substituting generic graph attention mechanisms with Fourier Neural Operators, we overcome the limitations of localized receptive fields when attempting to predict long-range conductivity on macromolecular chains. Furthermore, Uncertainty Weighting allows the simultaneous optimization of wildly divergent units (e.g., Pascals vs. Binary Probabilities) without severe gradient collapse.

1. Kendall, A., Gal, Y. & Cipolla, R. (2018). Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics. *CVPR*.
2. Li, Z. et al. (2021). Fourier Neural Operator for Parametric Partial Differential Equations. *ICLR*.
3. Krenn, M. et al. (2020). SELFIES: a robust representation of semantically constrained graphs with an explanatory surrogate. *Machine Learning: Science and Technology*.
4. *RDKit: Open-source cheminformatics*. https://www.rdkit.org
5. Wu, Z. et al. (2018). MoleculeNet: a benchmark for molecular machine learning. *Chemical Science*. (DeepChem Tox21)

## Roadmap

- [x] FNO1d C-VAE implementation
- [x] Kendall uncertainty weighting
- [x] SELFIES pipeline
- [x] DeepChem surrogates on synthetic data
- [ ] Real polymer data
- [ ] Tox21 toxicity surrogate
- [x] MMFF94 3D conformer generation
- [ ] BoTorch Bayesian Optimization (`inverse_bo.py`)
- [ ] GFN2-xTB conformer refinement
- [ ] Experimental validation collaboration
- [ ] Benchmark against PolyInfo literature values

## Contact & Collaboration

I am actively seeking research collaborations with experimental materials and neural interface labs. If you work in this space and are interested in applying these computational tools to your data, please reach out.

**Karthik**  
Email: karth@uw.edu  
LinkedIn: [linkedin.com/in/karthikeya-kusuma](https://linkedin.com/in/karthikeya-kusuma)
