# HIV Inhibitor Discovery Pipeline

This project contains a comprehensive data science and bioinformatics pipeline for discovering and validating HIV-1 protease inhibitors. 

## Overview
The project involves:
- **Data Preprocessing**: Cleaning and preparing chemical datasets.
- **Machine Learning**: Building ML models to predict inhibitory activity against HIV.
- **Molecular Docking**: Using docking simulations (e.g., AutoDock Vina) to validate the top predictions and understand molecular interactions.
- **Reporting**: Automated generation of academic papers, presentations, and comprehensive analysis reports.

## Files Structure

- `01_preprocessing.py`: Data cleaning and feature engineering.
- `02_ml_modeling.py`: Training predictive models using CatBoost and other algorithms.
- `03_top100_selection.py`: Identifying the top 100 drug candidates.
- `04_docking_pipeline.py` & `06_dock_remaining.py`: Automated molecular docking scripts.
- `generate_academic_paper.py`, `generate_presentation_report.py`: Scripts to generate final analysis documents.

## Requirements

Ensure you have the required Python packages installed. Key dependencies generally include `pandas`, `scikit-learn`, `catboost`, and molecular modeling libraries.

## How to Run
Run the scripts sequentially from `01_preprocessing.py` through to the final reporting scripts to reproduce the findings.
