# Algorithmic Compressibility of Dimensionless Physical Constants

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18760871.svg)](https://doi.org/10.5281/zenodo.18760871)

## 📌 Description

This repository contains the complete code and data for the study:  
**"Algorithmic Compressibility of Dimensionless Physical Constants Under Bounded Symbolic Grammars: A Negative Empirical Study"** (Brindel, 2026).

We investigate whether dimensionless physical constants exhibit statistically enhanced compressibility under bounded symbolic grammars, compared to random numbers and mathematical constants. The Mann-Whitney U test yields **p = 0.2754**, showing no significant difference [citation:1].

## 📊 Key Results

| Comparison | U statistic | p-value | Interpretation |
|------------|-------------|---------|-----------------|
| Physical vs Random | 268.0 | 0.2754 | H0 not rejected |
| Physical vs Mathematical | 33.0 | 0.6402 | H0 not rejected |

## 🧠 Grammar & Parameters (Frozen)

| Parameter | Value |
|-----------|-------|
| **Seed** | 42 |
| **N** | 5,000,000 trees per target |
| **Depth** | d = 3 |
| **S_INF** | 1000.0 (fixed) |
| **Constants** | {π, e, φ, √2, √3, √5} |
| **Coefficients** | a/b, a∈[-50,50]\{0}, b∈[1,20] |
| **Operations** | +, -, ×, ÷, pow, sqrt, log, exp |

## 📁 Repository Structure
# algorithmic-compressibility
Code and data for the study on algorithmic compressibility of physical constants (p=0.2754, negative result)

## ⚙️ Requirements

- Python 3.8+
- numpy
- scipy
- matplotlib

Install dependencies:

```bash
pip install numpy scipy matplotlib

algorithmic-compressibility/
├── compressibility_v2.py # Main Python script
├── compressibility_results_v2.json # Complete raw data
├── algorythmic-compressibility-by-judicael-brindel.pdf # Article
├── README.md # This file
└── LICENSE # MIT License

Run the main script:

bash
python compressibility_v2.py
Execution time: approximately 70 minutes on a standard CPU.
All results are deterministic given seed = 42

📄 Citation
If you use this code or data in your research, please cite:

bibtex
@software{brindel2026algorithmic,
  author       = {Brindel, Judicael},
  title        = {Algorithmic Compressibility of Dimensionless Physical Constants 
                   Under Bounded Symbolic Grammars: A Negative Empirical Study},
  year         = 2026,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.18760871},
  url          = {https://doi.org/10.5281/zenodo.18760871}
}
🔗 Links
Publication: https://doi.org/10.5281/zenodo.18760871

ORCID: 0009-0007-4590-9874

📜 License
This project is licensed under the MIT License - see the LICENSE file for details.

🤝 Contributing
This project is a completed, reproducible study. However, suggestions for extensions (depth 4-5, extended grammar) are welcome via issues.

👤 Author
Judicael Brindel
Independent Researcher, Cotonou, Benin
ORCID: 0009-0007-4590-9874 (à mettre à jour)

🙏 Acknowledgements
Computational assistance provided by Claude (Anthropic) for implementation and formal verification.
