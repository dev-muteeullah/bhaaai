BHAAAI - Student Academic Risk Prediction

Behavioral & Holistic Academic AI Twin (BHAAAI) is a Machine Learning project that predicts whether a student is Safe or At Risk based on academic performance and LMS engagement data.

Features
Student data preprocessing
Feature engineering
Binary classification using XGBoost
Decision Tree model
Random Forest model
Logistic Regression comparison
Model evaluation
Feature importance analysis
Student risk prediction
Project Structure

BHAAAI/

├── src/

├── data/

├── models/

├── outputs/

└── README.md

Requirements
Python 3.10 or above
pip

Install the required libraries:

pip install pandas numpy scikit-learn xgboost matplotlib seaborn shap joblib

or

pip install -r requirements.txt

Dataset

This project uses the Open University Learning Analytics Dataset (OULAD).

Download the dataset and place the following CSV files inside the data folder.

Required files:

assessments.csv
courses.csv
studentAssessment.csv
studentInfo.csv
studentRegistration.csv
studentVle.csv
vle.csv
Project Execution Order
Step 1 - Load Dataset

python src/dataset_loading.py

Step 2 - Clean Dataset

python src/cleaning.py

Step 3 - Preprocess Dataset

python src/preprocessing.py

Step 4 - Feature Engineering

python src/feature_engineering.py

Step 5 - Train XGBoost Model

python src/train_model.py

Step 6 - Evaluate Model

python src/evaluate_model.py

Step 7 - Train Decision Tree

python src/train_decision_tree.py

Step 8 - Train Random Forest

python src/train_random_forest.py

Step 9 - Compare Models

python src/compare_models.py

Step 10 - Plot Model Comparison Graph

python src/plot_model_comparison.py

Step 11 - Predict Student Risk

python src/predict.py

Machine Learning Models
Logistic Regression
Decision Tree
Random Forest
XGBoost (Final Model)
Final Model Performance
Metric	Value
Accuracy	90.40%
Precision	93.70%
Recall	87.71%
F1-Score	90.61%
ROC-AUC	96.69%
Generated Outputs

The following files are generated after running the project:

outputs/

cleaned_dataset.csv
final_dataset.csv
master_dataset.csv
model_comparison.csv
model_comparison_graph.png
shap_summary.png

Saved Models:

models/

xgboost_model.pkl
decision_tree_model.pkl
random_forest_model.pkl
label_encoders.pkl
Notes
The dataset is not included in this repository because it exceeds GitHub's file size limit.
Download the OULAD dataset separately and place it inside the data folder before running the project.
The trained model files may also be excluded depending on repository configuration.
Author

Muhammad Mutee Ullah

Department of Software Engineering

COMSATS University Islamabad
