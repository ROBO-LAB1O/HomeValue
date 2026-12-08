# HomeValue

HomeValue estimates house prices using the existing NumPy/Pandas Ridge model.
Visitors enter property details in the website; only model training and the
optional batch CLI require CSV files.

## Run locally

Activate the virtual environment and install dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Train or refresh the saved model if necessary:

```powershell
python train.py --data .\train.csv --target SalePrice
```

Start the local website:

```powershell
python server.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The form uses the actual
feature and category schema stored in `models/house_price_model.npz`.

## Deploy on Vercel

This project includes a FastAPI entrypoint (`app.py`), Vercel configuration,
Python version selection, and a `public/` frontend. The Vercel function loads
the existing model at instance startup; a prediction request does not retrain
it. `server.py` remains available for local use.

1. Make a **private GitHub repository** for the project and push the source
   files. The `.gitignore` keeps CSV datasets and local prediction output out
   of Git, while allowing the small saved model artifact to be committed. Include
   `models/house_price_model.npz`; the deployment cannot predict without it.
2. In Vercel, import that repository and deploy from its project root. Vercel
   detects the FastAPI app from `requirements.txt`; the Python function's
   `includeFiles` setting bundles the saved model, and `public/` serves the
   frontend assets.
3. Open the Vercel deployment URL and test the property form. The API schema
   comes from the bundled model at `/api/schema`; estimates are returned by
   `/api/estimate`.

The current workspace has not been linked to a GitHub repository or Vercel
account, so it has not been uploaded or published. Do not commit credentials.
The model was trained on historical Ames, Iowa sales; predictions for other
markets may not be meaningful. The website sends the entered property details
to the hosted service to calculate estimates. Avoid submitting personal or
sensitive information. Estimates are not appraisals or guaranteed sale prices.

## Batch prediction from CSV

The standalone command-line predictor remains available when you need batch
predictions:

```powershell
python predict.py --data .\new-houses.csv
```

The CSV must contain the saved model's feature columns. Predictions are written
to `predictions.csv` by default.
