# Crop Yield Prediction Dashboard

An AI-powered Streamlit application that estimates crop yield in tons per hectare from crop, season, state, area, production, rainfall, fertilizer, and pesticide inputs. The application uses a pretrained TabNet regression model and the preprocessing artifacts that were generated during model training.

> **Current implementation:** Python + Streamlit + TabNet.  
> React and FastAPI are not part of the current application.

## Technology badges

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-TabNet-EE4C2C?logo=pytorch&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Domain-AI%2FML-6F42C1)

## Table of contents

1. [Overview](#1-overview)
2. [Problem Statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [Key Features](#4-key-features)
5. [Screenshots and Demo](#5-screenshots-and-demo)
6. [System Architecture](#6-system-architecture)
7. [Technology Stack](#7-technology-stack)
8. [Project Structure](#8-project-structure)
9. [Installation and Setup](#9-installation-and-setup)
10. [Environment Configuration](#10-environment-configuration)
11. [Running the Application](#11-running-the-application)
12. [Application and Model Interface](#12-application-and-model-interface)
13. [Dataset and Data Sources](#13-dataset-and-data-sources)
14. [Methodology and Implementation](#14-methodology-and-implementation)
15. [Results and Evaluation](#15-results-and-evaluation)
16. [Limitations](#16-limitations)
17. [Future Scope](#17-future-scope)
18. [Contributing](#18-contributing)
19. [License](#19-license)
20. [Authors and Acknowledgements](#20-authors-and-acknowledgements)

## 1. Overview

The Crop Yield Prediction Dashboard provides an interactive interface for estimating agricultural yield. Users select categorical crop information and enter numeric agricultural and environmental measurements. The dashboard validates the inputs, applies the same preprocessing used for training, runs the pretrained TabNet model, and displays the estimated yield.

The application is intended as a decision-support and demonstration tool. It should not be treated as a guaranteed forecast or as a replacement for agronomic expertise.

## 2. Problem Statement

Crop yield depends on several interacting factors, including crop type, growing season, geographic location, cultivated area, production history, rainfall, fertilizer use, and pesticide use. Manual estimation can be slow and may not consistently account for these relationships.

This project addresses the problem by providing a repeatable machine-learning inference workflow that:

- collects the relevant input variables in one form;
- encodes categorical values consistently;
- derives additional ratio-based features;
- applies saved feature and target scalers; and
- returns a quick yield estimate through a simple web interface.

## 3. Objectives

- Build an accessible crop-yield prediction interface.
- Reuse a trained TabNet regression model for inference.
- Preserve the training-time preprocessing pipeline through saved artifacts.
- Support categorical inputs for crop, season, and state.
- Present the prediction with understandable units and context.
- Keep the application easy to run locally with a small dependency set.

## 4. Key Features

- Streamlit web dashboard with a centered, agriculture-themed layout.
- Dropdowns populated from the saved label encoders.
- Numeric inputs for:
  - area in hectares;
  - annual rainfall in millimeters;
  - production in tons;
  - fertilizer use in kilograms; and
  - pesticide use in kilograms.
- TabNet regression inference.
- Cached model and preprocessing-artifact loading using `st.cache_resource`.
- Derived features:
  - `Prod_per_Area = Production / (Area + 1)`;
  - `Rainfall_Fertilizer_Ratio = Annual_Rainfall / (Fertilizer + 1)`.
- Graceful handling of unseen categorical values through a fallback encoding.
- Required-field validation before prediction.
- Result cards showing predicted yield, crop, and season.

## 5. Screenshots and Demo

No screenshots or hosted demo URL are currently included in this repository.

To view the dashboard locally:

1. Follow the [installation instructions](#9-installation-and-setup).
2. Start Streamlit with `streamlit run app.py`.
3. Open the local URL printed by Streamlit, normally `http://localhost:8501`.
4. Select a crop, season, and state.
5. Enter positive numeric values for the agricultural inputs.
6. Select **Predict Crop Yield**.

For a polished project submission, add screenshots under a future `docs/images/` directory and link them here.

## 6. System Architecture

```text
User
  |
  v
Streamlit form (app.py)
  |
  +--> label_encoders.pkl
  |      Crop, Season, State encoding
  |
  +--> Feature engineering
  |      Derived ratios and placeholder Crop_Year
  |
  +--> scaler_X.pkl
  |      Numeric feature scaling
  |
  +--> TabNet model
  |      tabnet_crop_yield_model_v2.zip
  |
  +--> scaler_y.pkl
         Inverse-transform prediction
              |
              v
       Yield result in tons/hectare
```

The model and preprocessing artifacts are loaded once and cached for the Streamlit session. Prediction is performed in memory; the application does not currently use a database or external API.

## 7. Technology Stack

### Application

- **Python** - application and inference logic.
- **Streamlit** - interactive web interface.
- **Pandas** - construction of the model input data frame.
- **NumPy** - array composition and numerical operations.
- **Plotly** - visualization dependency included in the environment.

### Machine learning

- **PyTorch** - tensor and model runtime.
- **pytorch-tabnet** - TabNet regression model.
- **scikit-learn** - scalers and label-encoding artifacts.
- **joblib** - serialization and loading of preprocessing objects.

### Not currently used

- React frontend
- FastAPI backend
- REST or GraphQL endpoints
- Persistent database
- Authentication

## 8. Project Structure

```text
predictive/
├── app.py                         # Streamlit UI and prediction workflow
├── requirements.txt               # Python dependencies
├── tabnet_crop_yield_model_v2.zip # Saved TabNet model (model_params.json, network.pt)
├── label_encoders.pkl             # Encoders for Crop, Season, and State
├── scaler_X.pkl                  # Input-feature scaler
├── scaler_y.pkl                  # Target scaler
├── .gitignore                     # Local environment exclusions
└── README.md                      # Project documentation
```

The local `venv/` directory is an environment directory and is excluded from version control.

## 9. Installation and Setup

### Prerequisites

- Python 3.10 or a compatible newer Python version.
- `pip`.
- Approximately enough disk space for PyTorch and the saved model artifacts.

### Windows PowerShell

From the project directory:

```powershell
py -3.10 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell prevents script activation, run the following in a PowerShell session with appropriate permissions, or invoke the environment directly:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### macOS/Linux

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The model and `.pkl` files must remain in the project root because `app.py` loads them using relative paths.

## 10. Environment Configuration

No `.env` file or environment variables are required by the current implementation.

The following files are required at runtime:

| File | Purpose |
|---|---|
| `tabnet_crop_yield_model_v2.zip` | Saved TabNet model |
| `scaler_X.pkl` | Numeric input scaler |
| `scaler_y.pkl` | Prediction-target scaler |
| `label_encoders.pkl` | Encoders and available dropdown categories |

These artifacts should only be replaced with files produced by a compatible training pipeline. Changing feature order, encoder keys, or scaler definitions can make predictions invalid or cause runtime errors.

## 11. Running the Application

Activate the virtual environment and run:

```powershell
streamlit run app.py
```

Useful Streamlit options:

```powershell
streamlit run app.py --server.port 8501
streamlit run app.py --server.address localhost
```

Stop the server with `Ctrl+C`.

### Troubleshooting

- **Model file not found:** run the command from the project root and confirm all four runtime artifacts exist.
- **Import error:** activate the virtual environment and rerun `pip install -r requirements.txt`.
- **PowerShell activation error:** use the execution-policy command in the setup section or call `venv\Scripts\python.exe -m streamlit run app.py`.
- **Prediction failure after replacing artifacts:** verify that the replacement artifacts match the model's training feature order and encoder names.

## 12. Application and Model Interface

This project currently exposes a Streamlit UI rather than a FastAPI or REST API.

### User inputs

| Input | Type | Unit |
|---|---|---|
| Crop | Categorical | Selected from saved encoder classes |
| Season | Categorical | Selected from saved encoder classes |
| State | Categorical | Selected from saved encoder classes |
| Area | Decimal | Hectares |
| Annual Rainfall | Decimal | Millimeters |
| Production | Decimal | Tons |
| Fertilizer Used | Decimal | Kilograms |
| Pesticide Used | Decimal | Kilograms |

### Internal numeric feature order

The numeric data frame is assembled in this order before scaling:

```text
Crop_Year
Area
Production
Annual_Rainfall
Fertilizer
Pesticide
Prod_per_Area
Rainfall_Fertilizer_Ratio
```

`Crop_Year` is currently set to `0` for every prediction. The three encoded categorical values are then prepended to the scaled numeric features before the model call.

## 13. Dataset and Data Sources

The training dataset and its source citation are not included in the current repository. The repository contains inference artifacts only, so the exact number of records, collection period, geographic coverage, target definition, and train/validation/test split cannot be independently verified from the application code.

Before using this model for research or production, document:

- the dataset name and source URL or publication;
- licensing and permitted use;
- feature definitions and units;
- missing-value and outlier treatment;
- category vocabulary;
- split strategy and random seed;
- target definition and unit; and
- data version or collection date.

## 14. Methodology and Implementation

1. The application loads the TabNet regressor and preprocessing artifacts.
2. Dropdown options are read from the classes stored in `label_encoders.pkl`.
3. The user supplies categorical and numeric values.
4. Categorical values are converted to integer labels.
5. Two ratio features are calculated from the numeric inputs.
6. Numeric features are transformed using `scaler_X.pkl`.
7. Encoded categorical values and scaled numeric values are concatenated into the model input.
8. TabNet produces a scaled regression output.
9. `scaler_y.pkl` converts the output back to the original target scale.
10. The result is rounded to three decimal places and displayed as tons per hectare.

TabNet is an attention-based tabular deep-learning architecture. The model file is loaded with `pytorch_tabnet.tab_model.TabNetRegressor`; training code is not included in this repository.

## 15. Results and Evaluation

The repository does not include a training log, evaluation report, test predictions, or benchmark metrics such as MAE, RMSE, or R². Therefore, no verified accuracy claim is made here.

An appropriate evaluation report should include:

- MAE and RMSE in tons per hectare;
- R² and, where useful, MAPE;
- results on a held-out test set;
- performance by crop, season, and state;
- error analysis for extreme rainfall, area, and production values;
- comparison with a simple baseline; and
- model version and artifact checksum.

## 16. Limitations

- The model is only as reliable as its undocumented training data and preprocessing.
- `Crop_Year` is hard-coded to `0`, so year-to-year variation is not represented.
- Numeric fields are converted to floats but are not range-checked for negative or implausible values.
- Unseen categories are encoded as `-1`, which may not represent a meaningful category to the trained model.
- The model does not provide confidence intervals or uncertainty estimates.
- There is no authentication, audit trail, rate limiting, or persistent prediction history.
- Relative artifact paths make the application sensitive to the working directory.
- The repository does not include reproducible training code or evaluation metrics.
- Predictions should not be interpreted as agronomic, financial, or policy advice.

## 17. Future Scope

- Add the training and evaluation pipeline with versioned datasets.
- Record dataset provenance, feature definitions, and model metrics.
- Replace the hard-coded year with a validated year input.
- Add domain range validation and clearer error messages.
- Add prediction uncertainty and explainability views.
- Support batch CSV predictions and downloadable results.
- Add automated tests for feature engineering and artifact compatibility.
- Introduce a versioned model registry and artifact checksums.
- Add a FastAPI inference endpoint if programmatic access is needed.
- Add a React frontend only if a separate client application is required.
- Add monitoring for drift, latency, failures, and prediction distributions.
- Deploy with a reproducible container and CI checks.

## 18. Contributing

1. Create a feature branch.
2. Make a focused change.
3. Keep model artifacts and preprocessing changes synchronized.
4. Update this README when inputs, outputs, setup, or architecture changes.
5. Run the application locally and verify a representative prediction flow.
6. Submit a pull request describing the change and validation performed.

For model changes, also include the training-data version, feature order, evaluation metrics, and artifact-generation details.

## 19. License

No license file or license declaration is currently included in the repository. Until a license is added by the project owner, all rights are reserved by default. Do not redistribute the source, model, or serialized artifacts without permission.

## 20. Authors and Acknowledgements

- **Author:** Srikar
- **Modeling:** TabNet via `pytorch-tabnet`
- **Application framework:** Streamlit
- **Numerical and preprocessing ecosystem:** NumPy, Pandas, scikit-learn, and joblib

The application UI credits Srikar and identifies TabNet and Streamlit as the primary technologies.

---

# Detailed Technical Reference

The following sections provide additional implementation, operations, and maintenance details for developers, reviewers, and anyone preparing this project for deployment.

## 21. End-to-End User Workflow

The normal prediction workflow is:

1. The user starts the Streamlit process from the repository root.
2. Streamlit executes `app.py` and renders the page.
3. `load_artifacts()` loads the TabNet model, scalers, and label encoders.
4. The label-encoder classes populate the three dropdown controls.
5. The user selects:
   - a crop;
   - a season; and
   - a state.
6. The user enters numeric values for area, rainfall, production, fertilizer, and pesticide.
7. The user submits the form.
8. Each text value is converted to a Python `float`.
9. If one or more values cannot be converted, the page displays a warning and does not call the model.
10. If all values convert successfully, categorical and numeric preprocessing is performed.
11. The TabNet model returns a scaled prediction.
12. The target scaler converts the prediction to the original target scale.
13. The result is rounded to three decimal places.
14. The page displays the estimate in `tons/ha` together with the selected crop and season.

The application does not currently save the form submission, user identity, request timestamp, or prediction result.

## 22. Detailed Component Walkthrough

### 22.1 Artifact loading

`load_artifacts()` creates an empty `TabNetRegressor`, loads the serialized network from `tabnet_crop_yield_model_v2.zip`, and loads the three joblib files. Streamlit's `@st.cache_resource` decorator prevents the expensive model-loading operation from being repeated unnecessarily during normal page reruns.

The loader expects these exact relative paths:

```text
tabnet_crop_yield_model_v2.zip
scaler_X.pkl
scaler_y.pkl
label_encoders.pkl
```

Because the paths are relative, starting Streamlit from another working directory may produce a file-not-found error even when the files exist.

### 22.2 Category handling

The application obtains categories from:

```python
label_encoders['Crop'].classes_
label_encoders['Season'].classes_
label_encoders['State'].classes_
```

The values are sorted before being passed to Streamlit's `selectbox`. This means the UI category list is generated from the model artifact rather than manually maintained in the source code.

At prediction time, `safe_encode()` calls the corresponding encoder's `transform()` method. If transformation raises an exception, the function returns `-1`. The current UI normally prevents an unknown value from being entered, but this fallback exists for direct calls to the helper or modified interfaces.

### 22.3 Numeric conversion

The form uses text inputs instead of numeric widgets. The local `safe_float()` helper attempts `float(value)` and returns `None` when conversion fails. Empty strings, alphabetic text, and other non-numeric strings therefore produce the warning:

```text
Please fill in all numeric fields before predicting.
```

The current conversion accepts values such as scientific notation and negative numbers. It does not enforce domain-specific lower or upper bounds.

### 22.4 Feature engineering

Two features are calculated at inference time:

```python
prod_per_area = production / (area + 1)
rain_fert_ratio = rainfall / (fertilizer + 1)
```

The `+1` terms avoid division by zero but also change the mathematical interpretation of the ratios. These formulas must remain identical to the training pipeline. If training used a different formula, the serialized model and current inference code are not behaviorally aligned.

The year feature is currently assigned:

```python
crop_year = 0
```

This is a placeholder rather than a user-provided observation.

### 22.5 Scaling and model input construction

The engineered numeric values are placed in a one-row Pandas data frame. `scaler_X.transform(input_df)` applies the saved numeric preprocessing. The three encoded categorical values are then concatenated before the scaled numeric vector:

```text
[crop_enc, season_enc, state_enc,
 scaled_Crop_Year, scaled_Area, scaled_Production,
 scaled_Annual_Rainfall, scaled_Fertilizer, scaled_Pesticide,
 scaled_Prod_per_Area, scaled_Rainfall_Fertilizer_Ratio]
```

The final array is reshaped to `(1, number_of_features)` before calling `model_loaded.predict()`. The exact number of model features must match the model and scaler artifacts.

### 22.6 Target conversion

TabNet returns a scaled target array. `scaler_y.inverse_transform()` converts that array back to the original target scale. The first value in the first prediction row is converted to a Python float and rounded to three decimal places.

The displayed unit is `tons/ha`. This unit is meaningful only if the target used during training was measured in tons per hectare. The repository currently does not include the training script or target schema needed to independently confirm that assumption.

## 23. Input Contract and Validation Matrix

| Field | Required | Accepted by current code | Recommended domain validation |
|---|---:|---|---|
| Crop | Yes | One value from the saved crop encoder | Reject unknown or blank categories |
| Season | Yes | One value from the saved season encoder | Reject unknown or blank categories |
| State | Yes | One value from the saved state encoder | Reject unknown or blank categories |
| Area | Yes | Any value accepted by `float()` | Require a finite value greater than zero |
| Production | Yes | Any value accepted by `float()` | Require a finite non-negative value |
| Annual Rainfall | Yes | Any value accepted by `float()` | Require a finite non-negative value |
| Fertilizer | Yes | Any value accepted by `float()` | Require a finite non-negative value |
| Pesticide | Yes | Any value accepted by `float()` | Require a finite non-negative value |

This table distinguishes current behavior from recommended production behavior. The current application checks convertibility, not agricultural plausibility. For example, `-10` and `nan` may pass the basic conversion path even though they are not valid operational measurements.

## 24. Artifact Compatibility Checklist

Before replacing a model or preprocessing file, verify all of the following:

- The replacement model is a `TabNetRegressor` artifact loadable by the installed `pytorch-tabnet` version.
- The model expects the same categorical feature order: Crop, Season, State.
- The model expects the same numeric feature order listed in the [model interface](#12-application-and-model-interface).
- `scaler_X` was fitted on exactly the same eight numeric columns.
- `scaler_y` was fitted on the same target represented by the displayed result.
- `label_encoders` contains the exact keys `Crop`, `Season`, and `State`.
- The encoder classes use category spellings compatible with the intended UI.
- The model and all preprocessing files were produced from the same training run or a documented compatible pipeline.
- The artifacts are tested together before being copied into a deployment environment.

Replacing only one artifact can silently produce incorrect predictions even if the application starts successfully. A model version should therefore be treated as a complete bundle rather than as an independent `.zip` file.

## 25. Local Verification Checklist

After installation, perform this smoke test:

1. Confirm that the four runtime artifacts exist in the repository root.
2. Run `python -m pip check`.
3. Start the dashboard with `streamlit run app.py`.
4. Confirm that the page loads without an import or artifact error.
5. Confirm that Crop, Season, and State dropdowns contain values.
6. Submit the form with all numeric fields empty and verify that a warning appears.
7. Submit the form with invalid text in one numeric field and verify that a warning appears.
8. Submit the form with representative numeric values and verify that a result is shown.
9. Confirm that the displayed result includes `tons/ha`.
10. Stop the process with `Ctrl+C`.

The repository does not currently contain an automated test suite. This manual checklist is the minimum useful verification for the current application.

## 26. Suggested Automated Test Plan

Future automated tests should cover the following boundaries:

### Artifact tests

- all required files are present;
- `load_artifacts()` returns four objects;
- each encoder contains the expected key;
- the model can accept one correctly shaped feature row;
- the input scaler accepts the expected eight columns;
- the target scaler can inverse-transform a one-value prediction.

### Feature-engineering tests

- normal positive inputs produce finite ratios;
- area equal to zero does not raise a division-by-zero error;
- fertilizer equal to zero does not raise a division-by-zero error;
- the numeric column order is stable;
- the final input shape matches the model's expected shape.

### UI behavior tests

- empty required fields show a warning;
- malformed numeric text does not invoke inference;
- a successful call renders the prediction summary;
- model exceptions are surfaced as an error message;
- the displayed result uses three decimal places or fewer.

### Data-quality tests

- negative measurements are rejected once domain validation is added;
- `NaN` and infinite values are rejected;
- unknown categories are reported clearly rather than silently mapped;
- extremely large values are handled according to documented limits.

## 27. Deployment Guidance

### Streamlit Community Cloud or similar hosted service

For a hosted Streamlit deployment:

1. Push `app.py`, `requirements.txt`, `README.md`, and the required model artifacts to the deployment source.
2. Configure the entry point as `app.py`.
3. Use a Python runtime compatible with the pinned or resolved PyTorch and TabNet packages.
4. Confirm that the model artifact size is accepted by the hosting provider.
5. Launch the application and perform the smoke test.
6. Do not expose private training data or secrets in the repository.

The current project does not define a deployment manifest, Dockerfile, CI workflow, or cloud-specific configuration.

### Container deployment

A future container image should:

- use a supported Python base image;
- install dependencies from `requirements.txt`;
- copy the application and compatible model bundle;
- run as a non-root user;
- expose Streamlit's configured port;
- use a health-check strategy appropriate to the hosting platform; and
- avoid embedding private data or credentials in image layers.

A typical command for a future container entry point would be:

```text
streamlit run app.py --server.address=0.0.0.0 --server.port=8501
```

This command is guidance only; no container configuration is currently included.

## 28. Performance and Resource Considerations

- The model is loaded through Streamlit resource caching to reduce repeated initialization.
- Each prediction processes one row, so inference volume is expected to be small for the current interactive UI.
- PyTorch can consume substantial memory compared with a traditional scikit-learn model.
- The application has no request queue, concurrency policy, or explicit timeout configuration.
- Plotly is listed as a dependency and imported in `app.py`, although the current page does not render a Plotly chart.
- For higher traffic, use a dedicated inference service, bounded concurrency, model warm-up, and monitoring rather than relying on a single interactive Streamlit process.

## 29. Security, Privacy, and Safe Use

The current application has no login, authorization, tenant separation, or audit logging. Anyone who can access the running Streamlit URL may be able to submit predictions.

Before exposing it beyond a trusted local environment:

- place it behind an authenticated gateway;
- restrict network access;
- avoid collecting personally identifiable information;
- validate and bound all numeric inputs;
- review Streamlit configuration for unsafe exposure;
- pin and regularly audit dependencies;
- verify the provenance of serialized model files;
- protect model artifacts from unauthorized replacement; and
- document how prediction inputs and outputs are handled.

The application displays exception text in the UI when prediction fails. In a public deployment, error details should be reviewed so that internal paths or implementation details are not unnecessarily disclosed.

## 30. Reproducibility and Model Governance

The repository currently provides inference artifacts but not the complete training process. To make results reproducible, a future training package should record:

- source dataset and immutable version;
- preprocessing code;
- feature names and order;
- categorical encoder classes;
- scaler types and fitted parameters;
- model hyperparameters;
- random seeds;
- training hardware and software versions;
- train/validation/test split;
- evaluation metrics;
- artifact checksums; and
- model approval date and owner.

A model card should describe intended use, out-of-scope use, known biases, geographic coverage, error patterns, and the consequences of incorrect predictions.

## 31. Frequently Asked Questions

### Is this a React application?

No. The current UI is rendered by Streamlit from `app.py`. React is listed only as a possible future frontend technology.

### Is there a FastAPI endpoint?

No. The current project has no FastAPI server or REST endpoint. Predictions are made through the Streamlit page.

### Can I run the application without the model files?

No. The application loads the TabNet model, input scaler, target scaler, and label encoders during startup. All four are required for normal operation.

### Why are dropdown values not hard-coded?

The dropdown values are read from the saved label encoders. This keeps the UI aligned with the categories known by the model artifact.

### Why is the year not requested from the user?

The current implementation sets `Crop_Year` to `0` as a placeholder. A future version should define and validate a year input if the model was trained to use real year information.

### Does a successful prediction guarantee accuracy?

No. A successful model call only confirms that the software produced an output. Accuracy requires a documented held-out evaluation and depends on the quality and representativeness of the training data.

### What should I do if the result looks unrealistic?

Check the units and magnitude of every input, confirm that the model bundle matches the preprocessing files, review the target definition, and compare the result with a validated baseline or domain expert assessment.

## 32. Glossary

- **Artifact:** A saved file required to run inference, such as a model, scaler, or encoder.
- **Categorical feature:** A variable represented by named classes, such as crop or season.
- **Feature engineering:** Creating model inputs from raw values, such as the two ratio features.
- **Inference:** Using a trained model to produce a prediction for new input data.
- **Label encoder:** A transformer that maps category names to integer labels.
- **Regression:** A machine-learning task that predicts a numeric value.
- **Scaler:** A fitted transformer that changes numeric values to the scale expected by the model.
- **TabNet:** A neural-network architecture designed for tabular data.
- **Target:** The numeric quantity the model was trained to predict.
- **Yield:** The application output, displayed as tons per hectare.
