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

## Deploy on Render

1. In Render, create a **new Web Service** from the existing
   [HomeValue GitHub repository](https://github.com/ROBO-LAB1O/HomeValue).
   Do not replace the unrelated `atmos-weather` service.
2. Set the build command to `pip install -r requirements.txt` and the start
   command to `uvicorn app:app --host 0.0.0.0 --port $PORT`. Select the Free
   instance type to avoid paid compute.
3. Deploy from the project root. The FastAPI app serves the website from
   `public/`, exposes `/api/schema` and `/api/estimate`, and loads the saved
   model at startup.
4. Open the Render URL, submit a test estimate, and confirm the property form
   loads. Free services can spin down after inactivity, so their first request
   after a quiet period may take longer.

## Deploy on Vercel

This project includes a FastAPI entrypoint (`app.py`), Vercel configuration,
Python version selection, and a `public/` frontend. The Vercel function loads
the existing model at instance startup; a prediction request does not retrain
it. `server.py` remains available for local use.

1. Use the existing [HomeValue GitHub repository](https://github.com/ROBO-LAB1O/HomeValue);
   do not create a duplicate repository. The `.gitignore` keeps CSV datasets
   and local prediction output out of Git, while allowing the saved model
   artifact to be committed. Include `models/house_price_model.npz`; the
   deployment cannot predict without it.
2. In Vercel, import the existing repository and deploy from its project root.
   Vercel detects the FastAPI app from `requirements.txt`; the Python function's
   `includeFiles` setting bundles the saved model, and `public/` serves the
   frontend assets.
3. Open the Vercel deployment URL and test the property form. The API schema
   comes from the bundled model at `/api/schema`; estimates are returned by
   `/api/estimate`.

Do not commit credentials. The model was trained on historical Ames, Iowa
sales; predictions for other markets may not be meaningful. The website sends
the entered property details to the hosted service to calculate estimates.
Avoid submitting personal or sensitive information. Estimates are not
appraisals or guaranteed sale prices.

## Batch prediction from CSV

The standalone command-line predictor remains available when you need batch
predictions:

```powershell
python predict.py --data .\new-houses.csv
```

The CSV must contain the saved model's feature columns. Predictions are written
to `predictions.csv` by default.
