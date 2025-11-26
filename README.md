# Hospital Readmission Prediction
**Scenario:** Predict patient readmission risk within 30 days of discharge.

## Project Overview
This project demonstrates the AI Development Workflow for predicting patient readmissions. It includes:

- Data preprocessing and feature engineering
- Model training using Random Forest
- Model evaluation (confusion matrix, precision, recall)
- Deployment preparation (Flask API example)
- Ethical considerations and workflow diagram

## Repository Structure
- `data/` – Sample dataset for testing
- `notebooks/` – Jupyter notebooks for each workflow stage
- `src/` – Python scripts for preprocessing, training, and evaluation
- `deployment/` – Flask API for model integration
- `requirements.txt` – Python dependencies

## How to Run
1. Clone the repo
2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate   # Linux/macOS
   venv\Scripts\activate      # Windows
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run notebooks in order:
   - `1_data_preprocessing.ipynb`
   - `2_model_training.ipynb`
   - `3_model_evaluation.ipynb`
5. Optionally, test deployment:
   ```bash
   python deployment/model_api.py
   ```

## Ethical Considerations
- Patient privacy (HIPAA compliance)
- Bias mitigation in training data

## AI Workflow Diagram
```
Problem Definition → Data Collection → Preprocessing → Model Training → Evaluation → Deployment → Monitoring & Iteration
```

