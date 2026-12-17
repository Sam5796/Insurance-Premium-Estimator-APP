# Insurance Premium Estimator

**Live demo:** [insurance-premium-estimator-app-by-sam.streamlit.app](https://insurance-premium-estimator-app-by-sam.streamlit.app/)

A Streamlit app that estimates annual medical insurance charges from a person's age, sex, BMI, number of children and smoking status. It also shows how well the model performs and where it falls short.

Built with Python, pandas, scikit-learn, seaborn and Streamlit.

## What the app does

| Tab | What you can do |
|---|---|
| **Estimate** | Enter a profile and get an estimated annual charge |
| **Model performance** | See R², RMSE, coefficients and residual plots |
| **Explore data** | Compare charges by smoker, sex or region |

## Data

`insurance.csv` has 1,338 records with no missing values: `age`, `sex`, `bmi`, `children`, `smoker`, `region` and `charges` (the target).

## Model

- **Algorithm:** linear regression, chosen because its coefficients are easy to explain
- **Features:** age, sex, BMI, children and smoker. Sex and smoker are converted to 0/1, and `region` is used only for exploration
- **Split:** 80% training (1,070 rows), 20% test (268 rows), with a fixed random seed

### Results on the test set

| Metric | Value |
|---|---|
| R² | 0.732 |
| RMSE | $6,331 |
| MAE | $4,365 |

Training R² is 0.754, close to the test score, so there is little sign of overfitting.

### What drives the estimate

| Feature | Effect on estimated annual charges |
|---|---|
| Smoker | +$23,750 |
| Each additional child | +$578 |
| Each BMI point | +$316 |
| Each year of age | +$255 |
| Male | -$93 |

**Smoking matters most by far.** In the data, smokers average about $32,050 a year in charges, compared with about $8,434 for non-smokers.

## Run it locally

```bash
git clone https://github.com/Sam5796/Insurance-Premium-Estimator-APP.git
cd Insurance-Premium-Estimator-APP
pip install -r requirements.txt
streamlit run app.py
```

Then open `http://localhost:8501`.

## Project structure

```
├── app.py             # Streamlit app: model training, prediction and charts
├── insurance.csv      # dataset
├── requirements.txt
└── README.md
```

## Limitations

- Linear regression can produce negative values for low-risk profiles. The app shows these as $0 and says so.
- The model treats each feature separately, so it can't capture combined effects such as smoking together with a high BMI.
- This is a learning project. The estimates are not real insurance quotes.

## Next steps

- [ ] Add a smoker × BMI interaction term
- [ ] Compare with Random Forest and Gradient Boosting
- [ ] Use cross-validation instead of a single split
- [ ] Show a range with each estimate

## Author

**Samarth Naik** · [GitHub](https://github.com/Sam5796)
