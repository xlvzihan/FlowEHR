# Generative Flow Matching for High-Fidelity and Diverse Electronic Health Record Synthesis

This repository contains the implementation of our proposed generative modeling framework for synthesizing binary electronic health records (EHRs).  
The code is developed based on the EHRDiff repository, with substantial modifications to the model architecture, training objectives, and evaluation pipeline to support flow-matching-based generative modeling for structured clinical data.

This codebase is intended for research and reproducibility purposes only.

---

## Overview

Electronic Health Records (EHRs) are high-dimensional, sparse, and sensitive, which poses significant challenges for data sharing and secondary analysis.  
This project focuses on generating realistic and privacy-aware **binary EHR representations** using generative flow matching, enabling downstream analysis while mitigating privacy risks.

Key characteristics of this repository include:

- Support for **binary, multi-label EHR representations**
- Flow-matching-based generative modeling
- Evaluation of both statistical fidelity and downstream task utility
- Compatibility with retrospective and de-identified clinical data settings

---

## Requirements

We recommend using a dedicated conda environment.

```bash
conda create -n flowehr python=3.9
conda activate flowehr
pip install -r requirements.txt
````

---

## Data Preparation

This repository **does not provide any EHR datasets**.

Users are expected to prepare their own data in the form of a **binary patient–feature matrix**, where each row corresponds to a patient record and each column represents a clinical concept (e.g., diagnosis, procedure, medication).

### Example: ICD Code Processing

When working with diagnosis codes such as ICD-9, a common preprocessing strategy is to truncate codes to higher-level categories to reduce sparsity.
For example:

```python
def convert_to_3digit_icd9(dxStr):
    if dxStr.startswith('E') or dxStr.startswith('V'):
        return dxStr[:4] if len(dxStr) > 4 else dxStr
    else:
        return dxStr[:3] if len(dxStr) > 3 else dxStr
```

Users are responsible for ensuring that all data preprocessing complies with applicable data use agreements, institutional review board (IRB) approvals, and privacy regulations.

---

## Training

After preparing the binary EHR matrix, adjust the data path and model hyperparameters in the corresponding configuration file.

To start training:

```bash
python main.py --mode train --workdir <output_directory> --config <config_file>
```

Model checkpoints and training logs will be saved to the specified working directory.

---

## Sampling and Evaluation

To generate synthetic EHR samples from a trained model, update the checkpoint path in the configuration file and run:

```bash
python main.py --mode eval --workdir <output_directory> --config <config_file>
```

The evaluation pipeline supports comparisons between real and synthetic data using multiple statistical and downstream-task-based metrics.

---

## Notes on Privacy

This repository is designed for research on privacy-aware synthetic data generation.
While generative models can reduce direct data exposure, **synthetic data may still carry privacy risks** depending on model design and evaluation protocols.

Users are strongly encouraged to:

* Apply appropriate privacy evaluation metrics
* Avoid releasing synthetic data derived from sensitive clinical datasets without proper review
* Follow all institutional and legal requirements when working with real-world EHRs

---

<!-- ## Citation

If you find this code useful in your research, please cite our paper:

```bibtex
@article{yourpaper2025,
  title   = {Generative Flow Matching for Privacy-Preserving Synthesis of Binary Electronic Health Records},
  author  = {Author1 and Author2 and Author3},
  journal = {Journal Name},
  year    = {2025}
}
``` 

--- -->

## Acknowledgements

This codebase is developed based on the official implementation of
**EHRDiff: Exploring Realistic EHR Synthesis with Diffusion Models**:

* [https://github.com/sczzz3/EHRDiff](https://github.com/sczzz3/EHRDiff)

Parts of the original implementation were inspired by or adapted from:

* [DPDM](https://github.com/nv-tlabs/DPDM)
* [EDM](https://github.com/NVlabs/edm)

We thank the authors of these projects for making their work publicly available.
