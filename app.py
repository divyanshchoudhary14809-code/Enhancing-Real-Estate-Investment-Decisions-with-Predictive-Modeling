import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from model_utils import train_project, typical_property_row

st.set_page_config(
    page_title="Real Estate Investment | Predictive Modeling",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {max-width: 1440px; padding-top: 1.5rem; padding-bottom: 2.4rem;}
    .hero {padding: 1.35rem 1.6rem; border: 1px solid rgba(128,128,128,.24);
           border-radius: 16px; margin-bottom: 1.2rem;}
    .hero-kicker {font-size: .78rem; letter-spacing: .12em; text-transform: uppercase;
                  opacity: .72; font-weight: 700;}
    .hero h1 {font-size: 2rem; margin: .35rem 0;}
    .hero p {margin: 0; opacity: .82;}
    div[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.20);
        padding: .8rem 1rem; border-radius: 12px;}
    </style>
    """,
    unsafe_allow_html=True,
)


def money(value):
    return f"${value:,.0f}"


@st.cache_resource(show_spinner=False)
def load_models():
    return train_project()


with st.spinner("Preparing the housing data and training the models…"):
    try:
        assets = load_models()
    except Exception as exc:
        st.error("The dashboard could not load or train the project model.")
        st.exception(exc)
        st.info("Check that both source CSV files are in the repository root and requirements.txt is installed.")
        st.stop()

metrics = assets["metrics"]

with st.sidebar:
    st.title("🏡 Real Estate Analytics")
    st.caption("Predictive modeling · Ames, Iowa")
    page = st.radio(
        "Navigate",
        ["Overview", "Explore Data", "Model Performance", "Price Estimator", "Test Predictions", "Data Quality"],
    )
    st.divider()
    st.caption("Model: Gradient Boosting Regressor")
    st.caption("Data: project CSV files")

st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">Machine learning · Housing market analytics</div>
      <h1>Enhancing Real Estate Investment Decisions</h1>
      <p>Explore property data, compare regression models, inspect price drivers and estimate a property's sale price.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if page == "Overview":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Labeled training homes", f"{metrics['n_train']:,}")
    c2.metric("Unlabeled prediction homes", f"{metrics['n_test']:,}")
    c3.metric("Validation R²", f"{metrics['r2']:.3f}")
    c4.metric("Validation RMSE", money(metrics["rmse"]))

    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Project workflow")
        st.markdown(
            """
            1. Inspect and prepare housing records.
            2. Explore sale prices, property size, quality and neighborhoods.
            3. Engineer total area, bathrooms, property age, rooms and garage features.
            4. Compare five regression models and tune Gradient Boosting.
            5. Evaluate the selected model and predict prices for the unlabeled CSV.
            """
        )
        st.write("**Geographic scope:** Ames, Iowa. The dataset is historical, not a live property feed.")
    with right:
        p = metrics["params"]
        st.subheader("Selected model")
        st.metric("Gradient Boosting validation R²", f"{metrics['r2']:.4f}")
        st.write(f"Estimators: **{p['n_estimators']}**")
        st.write(f"Learning rate: **{p['learning_rate']}**")
        st.write(f"Maximum depth: **{p['max_depth']}**")

    st.subheader("Sale price distribution")
    fig = px.histogram(
        assets["train"], x="SalePrice", nbins=35, marginal="box",
        labels={"SalePrice": "Sale price (USD)"}, title="Labeled property sale prices",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "The validation metrics come from a 20% split of the labeled training CSV. "
        "They are not accuracy metrics for the separate unlabeled prediction CSV."
    )

elif page == "Explore Data":
    train = assets["train"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Labeled records", f"{len(train):,}")
    c2.metric("Input features", f"{assets['X'].shape[1]:,}")
    c3.metric("Median sale price", money(train["SalePrice"].median()))

    left, right = st.columns(2)
    with left:
        fig = px.scatter(
            train, x="GrLivArea", y="SalePrice", color="OverallQual",
            hover_data=["Neighborhood", "YearBuilt"], opacity=.7,
            labels={"GrLivArea": "Above-grade living area (sq ft)", "SalePrice": "Sale price (USD)"},
            title="Living area vs. sale price",
        )
        st.plotly_chart(fig, use_container_width=True)
    with right:
        prices = train.groupby("Neighborhood", as_index=False)["SalePrice"].median().sort_values("SalePrice")
        fig = px.bar(
            prices, x="SalePrice", y="Neighborhood", orientation="h",
            labels={"SalePrice": "Median sale price (USD)"}, title="Median sale price by neighborhood",
        )
        st.plotly_chart(fig, use_container_width=True)

    quality = train.groupby("OverallQual", as_index=False)["SalePrice"].median()
    fig = px.line(
        quality, x="OverallQual", y="SalePrice", markers=True,
        labels={"OverallQual": "Overall quality (1–10)", "SalePrice": "Median sale price (USD)"},
        title="Median sale price by overall quality",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Training data preview")
    st.dataframe(train.head(20), use_container_width=True, hide_index=True)

elif page == "Model Performance":
    st.subheader("Regression model comparison")
    comparison = assets["comparison"]
    st.dataframe(
        comparison.style.format({"MSE": "{:,.0f}", "RMSE": "${:,.0f}", "R2 Score": "{:.4f}"}),
        use_container_width=True, hide_index=True,
    )
    fig = px.bar(
        comparison.sort_values("R2 Score"), x="R2 Score", y="Model", orientation="h",
        labels={"R2 Score": "Validation R²"}, title="Validation R² by regression model",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Gradient Boosting hyperparameter tuning")
    st.dataframe(
        assets["tuning"].style.format(
            {"learning_rate": "{:.2f}", "MSE": "{:,.0f}", "RMSE": "${:,.0f}", "R2 Score": "{:.4f}"}
        ),
        use_container_width=True, hide_index=True,
    )

    st.subheader("Actual vs. predicted prices on validation data")
    valid = assets["validation"]
    fig = px.scatter(
        valid, x="Actual SalePrice", y="Predicted SalePrice", hover_data=["Residual"], opacity=.65,
        labels={"Actual SalePrice": "Actual price (USD)", "Predicted SalePrice": "Predicted price (USD)"},
    )
    low = min(valid["Actual SalePrice"].min(), valid["Predicted SalePrice"].min())
    high = max(valid["Actual SalePrice"].max(), valid["Predicted SalePrice"].max())
    fig.add_trace(go.Scatter(x=[low, high], y=[low, high], mode="lines", name="Ideal prediction"))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Feature importance")
    top = assets["importance"].head(20).sort_values("Importance")
    fig = px.bar(top, x="Importance", y="Feature", orientation="h", title="Top 20 model features")
    st.plotly_chart(fig, use_container_width=True)
    p = metrics["params"]
    st.info(
        f"Selected parameters: n_estimators={p['n_estimators']}, learning_rate={p['learning_rate']}, "
        f"max_depth={p['max_depth']}. Validation RMSE: {money(metrics['rmse'])}; R²: {metrics['r2']:.4f}."
    )
    st.warning(
        "The same 20% validation split is used for model comparison and parameter selection. "
        "The resulting score may be optimistic; use nested cross-validation or an untouched labeled test set for a stronger assessment."
    )

elif page == "Price Estimator":
    st.subheader("Estimate a property's sale price")
    st.write(
        "Set the main property characteristics. Unedited fields use typical values from the training data, "
        "so treat the output as an exploratory estimate rather than a formal appraisal."
    )
    raw = assets["raw_train"]
    columns = assets["X"].columns.tolist()
    base = typical_property_row(raw, columns)
    neighborhoods = sorted(raw["Neighborhood"].dropna().astype(str).unique())
    kitchen_values = [v for v in ["Ex", "Gd", "TA", "Fa", "Po"] if v in raw["KitchenQual"].astype(str).unique()]
    usual_neighborhood = str(raw["Neighborhood"].mode().iloc[0])
    usual_kitchen = str(raw["KitchenQual"].mode().iloc[0])

    with st.form("price_estimator"):
        a, b, c = st.columns(3)
        with a:
            neighborhood = st.selectbox("Neighborhood", neighborhoods, index=neighborhoods.index(usual_neighborhood))
            quality = st.slider("Overall quality", 1, 10, 6)
            lot_area = st.number_input("Lot area (sq ft)", 500, 100000, 9500, step=250)
        with b:
            living_area = st.number_input("Above-grade living area (sq ft)", 300, 6000, 1500, step=50)
            basement_area = st.number_input("Basement area (sq ft)", 0, 4000, 800, step=50)
            year_built = st.slider("Year built", 1875, 2010, 1975)
        with c:
            garage_cars = st.selectbox("Garage capacity (cars)", [0, 1, 2, 3, 4], index=2)
            full_baths = st.selectbox("Full bathrooms", [0, 1, 2, 3, 4], index=2)
            bedrooms = st.selectbox("Bedrooms above grade", list(range(1, 8)), index=2)
            kitchen_quality = st.selectbox("Kitchen quality", kitchen_values, index=kitchen_values.index(usual_kitchen))
        submitted = st.form_submit_button("Estimate sale price", type="primary")

    if submitted:
        row = base.copy()
        row.loc[0, "Neighborhood"] = neighborhood
        row.loc[0, "OverallQual"] = quality
        row.loc[0, "LotArea"] = lot_area
        row.loc[0, "GrLivArea"] = living_area
        row.loc[0, "TotalBsmtSF"] = basement_area
        row.loc[0, "YearBuilt"] = year_built
        sale_year = min(2010, max(int(row.loc[0, "YrSold"]), year_built))
        row.loc[0, "YrSold"] = sale_year
        row.loc[0, "YearRemodAdd"] = max(year_built, min(int(row.loc[0, "YearRemodAdd"]), sale_year))
        row.loc[0, "TotRmsAbvGrd"] = bedrooms + max(
            0, round((raw["TotRmsAbvGrd"] - raw["BedroomAbvGr"]).median())
        )
        row.loc[0, "GarageCars"] = garage_cars
        garage_area_values = raw.loc[raw["GarageCars"] == garage_cars, "GarageArea"].dropna()
        typical_garage_area = garage_area_values.median() if not garage_area_values.empty else raw["GarageArea"].median()
        row.loc[0, "GarageArea"] = 0 if garage_cars == 0 else typical_garage_area
        if garage_cars == 0:
            row.loc[0, "GarageYrBlt"] = float("nan")
            for col in ["GarageType", "GarageFinish", "GarageQual", "GarageCond"]:
                if col in row:
                    row.loc[0, col] = "None"
        if basement_area == 0:
            for col in ["BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "BsmtFullBath", "BsmtHalfBath"]:
                if col in row:
                    row.loc[0, col] = 0
            for col in ["BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"]:
                if col in row:
                    row.loc[0, col] = "None"
        row.loc[0, "FullBath"] = full_baths
        row.loc[0, "BedroomAbvGr"] = bedrooms
        row.loc[0, "KitchenQual"] = kitchen_quality
        row["TotalSF"] = row["TotalBsmtSF"] + row["1stFlrSF"] + row["2ndFlrSF"]
        row["TotalBath"] = row["FullBath"] + .5 * row["HalfBath"] + row["BsmtFullBath"] + .5 * row["BsmtHalfBath"]
        row["TotalRooms"] = row["TotRmsAbvGrd"]
        row["HouseAge"] = row["YrSold"] - row["YearBuilt"]
        row["RemodAge"] = row["YrSold"] - row["YearRemodAdd"]
        row["GarageSpace"] = row["GarageCars"] * row["GarageArea"]
        row["HasGarage"] = (row["GarageArea"] > 0).astype(int)
        row["HasBasement"] = (row["TotalBsmtSF"] > 0).astype(int)
        estimate = float(assets["model"].predict(row.reindex(columns=columns))[0])
        st.success("Property estimate generated")
        st.metric("Estimated sale price", money(estimate))
        st.caption("Historical Ames, Iowa model output — not a current market valuation or guaranteed sale price.")

elif page == "Test Predictions":
    st.subheader("Predictions for the separate unlabeled CSV")
    st.write(
        "This file contains property features but no SalePrice target. The model is refitted on all labeled "
        "training rows before producing the estimates below."
    )
    pred = assets["predictions"]
    a, b = st.columns(2)
    a.metric("Predicted properties", f"{len(pred):,}")
    b.metric("Median predicted price", money(pred["Predicted SalePrice"].median()))
    st.dataframe(pred.head(30).style.format({"Predicted SalePrice": "${:,.0f}"}), use_container_width=True, hide_index=True)
    st.download_button(
        "Download all predictions (CSV)", pred.to_csv(index=False).encode("utf-8"),
        file_name="housing_streamlit_predictions.csv", mime="text/csv", type="primary",
    )
    fig = px.histogram(pred, x="Predicted SalePrice", nbins=30, title="Distribution of predicted prices")
    st.plotly_chart(fig, use_container_width=True)

elif page == "Data Quality":
    raw_train, raw_test = assets["raw_train"], assets["raw_test"]
    years = pd.concat([raw_train["YrSold"], raw_test["YrSold"]], ignore_index=True)
    a, b, c = st.columns(3)
    a.metric("Training rows with target", f"{len(raw_train):,}")
    b.metric("Prediction rows without target", f"{len(raw_test):,}")
    c.metric("Duplicate training rows", f"{raw_train.duplicated().sum():,}")
    checks = pd.DataFrame([
        ["Training target", "SalePrice is present"],
        ["Prediction target", "SalePrice is not present"],
        ["Structural missing categories", "Represented as 'None' where absence means the feature does not exist"],
        ["Other missing values", "Imputed inside the model pipeline after the validation split"],
        ["Sale years", f"{int(years.min())}–{int(years.max())}"],
        ["Geographic scope", "Ames, Iowa"],
        ["TotalRooms calculation", "Uses TotRmsAbvGrd only; bedrooms are already included"],
    ], columns=["Check", "Result"])
    st.dataframe(checks, use_container_width=True, hide_index=True)
    st.warning(
        "This is historical data, not live market data. The validation split is reused during parameter selection, "
        "so performance may be optimistic. The Streamlit app retrains using corrected TotalRooms engineering and "
        "fold-specific imputation; its metrics and predictions can differ from the older exported CSV results."
    )

st.divider()
st.caption("Project showcase · Historical Ames, Iowa data · Predictions require independent review before financial decisions.")
