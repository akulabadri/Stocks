# New York Stock Price Analysis & ARIMA Forecast

Time-series analysis and ARIMA forecasting on split-adjusted New York Stock Exchange prices (`prices-split-adjusted.csv.gz`), available both as a Jupyter Notebook (`Stock.ipynb`) and an interactive Streamlit web app (`app.py`).

## Files
- `index.html` — Static web report for GitHub Pages (all charts, tables, and outputs from `Stock.ipynb`)
- `app.py` — Interactive Streamlit web application
- `Stock.ipynb` — Original Jupyter Notebook analysis
- `prices-split-adjusted.csv.gz` — Compressed stock price dataset (~15.5 MB)
- `requirements.txt` — Python dependencies for local & cloud deployment

## Host Free on GitHub Pages (Static Report)
1. Push this folder to a GitHub repository.
2. In your GitHub repo, go to **Settings → Pages**.
3. Under **Build and deployment**, set **Source** to **Deploy from a branch**, select `main` and `/ (root)`, and click **Save**.
4. Your site will be live at `https://<your-username>.github.io/<your-repo-name>/`.

## Run Locally
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Deploy Free on Streamlit Community Cloud
1. Push this folder to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select your repository, set **Main file path** to `app.py`, and click **Deploy**.
