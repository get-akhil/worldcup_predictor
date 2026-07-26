# AI World Cup Winner Predictor

## 1. Overview
This project implements a Machine Learning and Monte Carlo simulation framework to forecast the outcomes of international football tournaments. The system processes historical match data, applies exponential time-decay weighting, calculates rolling team form, and fits a multinomial classification model to output calibrated match probabilities. A 10,000-run Monte Carlo simulation engine uses these probabilities to model tournament brackets, group stages, and knockout rounds to determine overall tournament win probabilities.

---

## 2. Key Methodology and Technical Features

* **Data Filtering & Scope:** Processes match data from 2002 to present, removing historical matches that do not reflect modern international squad dynamics.
* **Exponential Time-Decay Weighting:** Applies a mathematical decay weighting function $W = e^{-\lambda \cdot t}$ (where $\lambda = 0.1$) to prioritize recent performance during model fitting.
* **Rolling Form Pipeline:** Computes dynamic rolling 5-match performance averages (`T1_Form`, `T2_Form`) for competing national teams based on historical match outcomes.
* **Probabilistic Classification Model:** Uses `LogisticRegression` to generate multi-class probability vectors $[P(\text{Loss}), P(\text{Draw}), P(\text{Win})]$ for any given team pairing.
* **Monte Carlo Simulation Engine:** Simulates 10,000 iterations of group stages and knockout matches (incorporating 50/50 penalty tiebreakers for draws in knockout stages) to produce stable probability distributions of tournament champions.

---

## 3. Directory Structure

```text
world_cup_predictor/
│
├── data/
│   ├── raw/                  # Source CSV files (Excluded from version control)
│   └── processed/            # Intermediate datasets and calculated features
│
├── notebooks/
│   └── exploration.ipynb     # Primary notebook for feature engineering, training, and simulation
│
├── .gitignore                # Version control exclusions
├── requirements.txt          # Python environment dependencies
└── README.md                 # Project documentation

```
## 4. Environment Setup & Execution

```text
Prerequisites
Python 3.9 or higher

Jupyter Notebook environment or VS Code Jupyter Extension

Installation Steps
Clone the repository:

Bash
git clone [https://github.com/YOUR-USERNAME/world-cup-predictor.git](https://github.com/YOUR-USERNAME/world-cup-predictor.git)
cd world-cup-predictor
Configure Virtual Environment:

Bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
Install Required Packages:

Bash
pip install -r requirements.txt
Run the Simulation Pipeline:
Open notebooks/exploration.ipynb and execute all cells sequentially to run the data preprocessing, model training, and Monte Carlo tournament simulation.

```
## 5. Model Architecture & Pipeline Flow

```text
[Raw Match Data] 
       │
       ▼
[Date Filtering (2002+)]
       │
       ▼
[Feature Engineering: Rolling Form & Time Weights]
       │
       ▼
[Logistic Regression Classifier Training]
       │
       ▼
[Match Probability Matrix Generation]
       │
       ▼
[Monte Carlo Engine (10,000 Tournament Runs)]
       │
       ▼
[Final Win Probability Distribution]