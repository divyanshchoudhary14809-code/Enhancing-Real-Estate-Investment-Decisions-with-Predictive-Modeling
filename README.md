# Enhancing Real Estate Investment Decisions with Predictive Modeling

An end-to-end machine learning project that explores residential sale-price patterns and estimates property prices from historical housing records in **Ames, Iowa**.

## Project workflow

- Data inspection and missing-value handling
- Exploratory data analysis of sale prices, living area, quality and neighborhood
- Feature engineering for total area, bathrooms, porch/deck area, property age, rooms and garage characteristics
- Comparison of Linear Regression, Ridge Regression, Random Forest, Extra Trees and Gradient Boosting
- Gradient Boosting hyperparameter tuning
- Validation diagnostics and feature-importance analysis
- Price estimates for a separate unlabeled property dataset

## Run the Streamlit dashboard

1. Clone or download this repository.
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Start the app from the repository root:
   ```bash
   streamlit run app.py
   ```

The dashboard includes an overview, interactive data exploration, model comparison and tuning, a property price estimator, predictions for the unlabeled CSV, and data-quality notes.

## Deploy with Streamlit Community Cloud

1. Open [Streamlit Community Cloud](https://streamlit.io/cloud) and connect your GitHub account.
2. Select this repository and the `main` branch.
3. Set the app file path to `app.py`.
4. Deploy. Keep both source CSV files in the repository root; the app reads them directly.

## Data files

- `Housing-project-train-data.csv`: labeled property records containing `SalePrice`.
- `Housing-project-test-data.csv`: property records without a `SalePrice` target; the app generates predictions for these rows.
- `code.ipynb`: the step-by-step notebook covering the project methodology.
- `Housing-Data-Description.txt`: definitions of the housing dataset fields.
- `project 1 report.docx` and `Surprise_Housing_Predictive_Modeling.pptx`: supporting project report and presentation.

## Important methodology notes

- The geographic fields describe neighborhoods within **Ames, Iowa**. The notebook's earlier reference to an Australian housing expansion has been corrected.
- The model pipeline handles ordinary missing values inside each training fold. Missing category values that represent the absence of a feature (for example, no garage or no basement) are represented explicitly.
- `TotRmsAbvGrd` already includes bedrooms. The engineered `TotalRooms` feature therefore uses `TotRmsAbvGrd` directly instead of adding `BedroomAbvGr` a second time.
- The dashboard retrains the model from the source CSVs when its cache is empty. Its comparison, tuning, importance and prediction outputs may differ from the older precomputed CSV exports in the repository, which were generated before the feature-engineering and imputation corrections.
- Validation metrics are calculated on a 20% split of the labeled training data. That same split is used during hyperparameter selection, so the reported score may be optimistic. Use nested cross-validation or a separate untouched labeled test set for a stronger final evaluation.
- The second CSV has no ground-truth sale prices. Predictions can be produced for it, but its accuracy cannot be measured from the available files.
- These records are historical and are not live market data. Model estimates are exploratory screening outputs, not appraisals, guaranteed sale prices or stand-alone investment recommendations.

## Main technologies

Python, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Plotly and Streamlit.
