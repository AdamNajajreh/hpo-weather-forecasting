# Conventional vs. Evolutionary Hyperparameter Optimization for Weather Forecasting

Semester project for Evolutionary Computation at Lawrence Technological University.

A seq2seq LSTM predicts the temperature for the next 24 hours from the past 72 hours of the Jena Weather Dataset.
Five hyperparameter optimization methods are compared: Random Search, Bayesian Optimization, Hyperband, (1+1)-ES and a Genetic Algorithm.

## Folders

- `src/` – data preprocessing, model and training functions
- `notebooks/` – one notebook per step (run them in order 01 → 10)
- `data/processed/` – train, validation and test data
- `results/` – CSV files with every trained model of each method
- `models/` – best model of each method (weights + hyperparameters)
- `figures/` – figures for the paper

## Notebooks

| Notebook              | Content                                   |
| --------------------- | ----------------------------------------- |
| 01_eda                | Look at the dataset                       |
| 02_preprocessing      | Clean, resample, split and scale the data |
| 03_baseline_TFT       | Baseline TFT model                        |
| 04_baseline_LSTM      | Baseline LSTM model                       |
| 05_keras_tuner        | Bayesian Optimization                     |
| 06_keras_hyperband    | Hyperband                                 |
| 07_keras_random       | Random Search                             |
| 08_evolution_strategy | (1+1)-ES with the 1/5 success rule        |
| 09_genetic_algorithm  | Genetic Algorithm                         |
| 10_comparison         | Results table and figures                 |

## Run

```
pip install tensorflow keras keras-tuner kagglehub numpy pandas matplotlib
```

The dataset is downloaded automatically from Kaggle in the first notebooks.

# **Take-home Assignment Disclaimer**

- Author Name: Adam Najajreh (LTU ID: 000813397)
- Computing platform: Local
- Work Ownership: This work is my own. It is not a copy from someone (Yes/No): Yes
- GenAI Assistance: Percentage of code generated with AI tools: **50%** (If greater than 0%, briefly describe how AI was used: Explaining some parts of code and problem understanding)
- Understanding: I understand every part of this code (Yes/No): Yes
- Confidence: I am confident that I can modify, adapt, and extend this code on my own (Yes/No): Yes
