# Titanic EDA — Exploratory Data Analysis

## Project Overview
Complete exploratory data analysis on the Titanic passenger
dataset to uncover survival patterns before building an 
ML prediction model.

## Dataset
- 891 passengers, 15 columns
- Source: Seaborn built-in dataset (original from Kaggle)
- Target variable: survived (0 = died, 1 = survived)

## Key Findings
- Only 38.4% of passengers survived
- Gender was the strongest survival factor — 74% of females survived vs 19% of males
- Passenger class strongly determined survival — 1st class had 63% survival rate
- Children had highest survival rate at 58%
- Fare is heavily right-skewed — log transformation recommended

## Steps Performed
1. Data loading and initial exploration
2. Missing value analysis and treatment
3. Feature engineering (family_size, is_alone, age_group)
4. 7 visualizations covering survival patterns
5. Correlation analysis for feature selection

## Tech Stack
- Python 3.14
- Pandas, NumPy, Matplotlib, Seaborn

## Charts
All charts are saved in the charts/ folder

## How to Run
pip install pandas numpy matplotlib seaborn
python titanic_eda.py