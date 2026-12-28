# HealthAI V3
Educational diabetes classification prototype. Fictional inputs only.

Windows PowerShell in VS Code (Python 3.11 recommended):
```powershell
python -m venv venv
Set-ExecutionPolicy -Scope Process RemoteSigned
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```
Copy your original trusted diabetes_model.pkl and background_data.csv into this folder. Use the original scikit-learn version for pickle compatibility. If unavailable, run `python train_model.py` (downloads public dataset and retrains using original procedure; results may differ by library version).
Run `python app.py`. In another terminal run `python -m http.server 5500 --directory landing`. Open http://localhost:5500. Dashboard is http://127.0.0.1:7860.
For Vercel deploy only landing/ as a static site; edit dashboard URL in index.html to your separately hosted Gradio URL. For Python hosting set HOST=0.0.0.0 and PORT as required. Do not submit real health information.
Model binaries are not bundled. Runtime not tested here.
