# T3: Build and compare multiple machine learning models for a real prediction problem

- **Intern:** Krishnan S
- **Domain:** Data Science with Python (26T-M2-DSP)
- **Project:** 26T-M2-DSP-P02, Lead Conversion Prediction
- **Main output:** Model comparison report (model_comparison.csv)

## Goal
Train four different models on the same data and compare them fairly to pick one for tuning.

## What was done
- Split the data 80% training and 20% testing (stratified, random_state 42).
- Trained Logistic Regression, Decision Tree, Random Forest and Gradient Boosting, all with balanced class weights.
- Compared them using 5-fold cross-validation AUC, test AUC, recall, precision and F1.
- Saved the table as model_comparison.csv.

## Dataset
Public [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) data (bank-additional-full.csv) from a Portuguese bank's phone campaigns. It is not company data.

## Results
| Model | CV AUC | Test AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.791 | 0.800 | 0.643 | 0.358 | 0.460 |
| Decision Tree | 0.776 | 0.792 | 0.631 | 0.389 | 0.482 |
| Random Forest | 0.797 | 0.813 | 0.630 | 0.426 | 0.509 |
| Gradient Boosting | 0.798 | 0.813 | 0.654 | 0.401 | 0.497 |

Gradient Boosting had the best cross-validation AUC (0.798) and was chosen for tuning in T4. It is very close to Random Forest (0.797), which had higher precision and F1. AUC was used to choose because it measures how well the model ranks leads.

Settings: Logistic Regression with scaling (max_iter 1000), Decision Tree max_depth 5, Random Forest 200 trees with max_depth 10, and Gradient Boosting with default settings.

## Files
- `T3_Model_Comparison.ipynb`
- `T3_Report.pdf`
- `requirements.txt`

Data files that are not stored here: features.csv (input) and model_comparison.csv (output), both from the Colab file panel.

## How to run
1. Open the notebook in Google Colab (or Jupyter).
2. Run all cells from top to bottom. The Setup cell rebuilds the files from earlier tasks if they are missing, and downloads the dataset if needed.
3. Install the packages in `requirements.txt` first if you run it on your own computer: `pip install -r requirements.txt`.

## Notes
- Everything is for learning and the internship; the model should support decisions, not make them alone.
- The data is from 2008 to 2010, so a real use would need retraining on current company data.
