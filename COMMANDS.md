# 🎯 Command Reference - Titanic Survival Prediction

Quick reference for all important commands in the project.

---

## 📦 INSTALLATION

### Install All Dependencies
```bash
pip install -r requirements.txt
```

### Install Specific Packages (if needed)
```bash
pip install pandas numpy scikit-learn plotly streamlit shap lime joblib jupyter
```

### Create Virtual Environment (Recommended)
```bash
# Create
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on macOS/Linux
source venv/bin/activate
```

---

## 🚀 RUNNING THE PROJECT

### Complete Pipeline (Recommended First Run)
```bash
python run_pipeline.py
```
**This runs:** Preprocessing → Training → Explainability

### Individual Components

#### 1. Data Preprocessing
```bash
python preprocessing.py
```
**Output:** Processed datasets in `processed/` folder

#### 2. Model Training
```bash
python train_models.py
```
**Output:** Trained models in `models/` folder + HTML reports

#### 3. Model Explainability
```bash
python explainability.py
```
**Output:** SHAP and LIME visualizations in `reports/` folder

#### 4. Web Application
```bash
streamlit run app.py
```
**Output:** Opens browser at http://localhost:8501

#### 5. Jupyter Notebook
```bash
jupyter notebook Titanic_Analysis.ipynb
```
**Output:** Opens Jupyter in browser

---

## 🛠️ DEVELOPMENT COMMANDS

### Check Python Version
```bash
python --version
```
Should be 3.8 or higher

### List Installed Packages
```bash
pip list
```

### Freeze Requirements
```bash
pip freeze > requirements.txt
```

### Check Streamlit Version
```bash
streamlit --version
```

---

## 📊 TESTING COMMANDS

### Test Preprocessing
```python
python -c "from preprocessing import load_and_preprocess_data; load_and_preprocess_data()"
```

### Test Model Loading
```python
python -c "import joblib; import config; model = joblib.load(config.BEST_MODEL_FILE); print('Model loaded successfully!')"
```

### Test Imports
```python
python -c "import pandas; import sklearn; import streamlit; import shap; print('All imports successful!')"
```

---

## 🔍 INSPECTION COMMANDS

### View Dataset Info
```python
python -c "import pandas as pd; df = pd.read_csv('raw/train.csv'); print(df.info())"
```

### Check File Sizes
```bash
# Windows
dir /s

# macOS/Linux
du -sh *
```

### Count Lines of Code
```bash
# Windows (PowerShell)
Get-ChildItem -Recurse -Filter *.py | Get-Content | Measure-Object -Line

# macOS/Linux
find . -name '*.py' | xargs wc -l
```

---

## 📁 FILE OPERATIONS

### Create Missing Directories
```python
python -c "from pathlib import Path; Path('processed').mkdir(exist_ok=True); Path('models').mkdir(exist_ok=True); Path('reports').mkdir(exist_ok=True); print('Directories created!')"
```

### Clean Generated Files
```bash
# Windows
rmdir /s /q processed models reports

# macOS/Linux
rm -rf processed models reports
```

### Backup Project
```bash
# Create backup folder
mkdir backup

# Copy important files
copy *.py backup\
copy *.md backup\
copy requirements.txt backup\
```

---

## 🌐 STREAMLIT COMMANDS

### Run with Custom Port
```bash
streamlit run app.py --server.port 8502
```

### Run in Headless Mode
```bash
streamlit run app.py --server.headless true
```

### Clear Streamlit Cache
```bash
streamlit cache clear
```

### Stop Streamlit
```
Ctrl + C (in terminal)
```

---

## 🐍 PYTHON INTERACTIVE COMMANDS

### Start Python REPL
```bash
python
```

### Quick Model Test
```python
>>> import joblib
>>> import pandas as pd
>>> from preprocessing import TitanicDataProcessor
>>> 
>>> # Load model
>>> model = joblib.load('models/best_model.pkl')['model']
>>> 
>>> # Load data
>>> X_test = pd.read_csv('processed/X_test.csv')
>>> 
>>> # Make prediction
>>> prediction = model.predict(X_test.head(1))
>>> print(f"Prediction: {prediction[0]}")
```

---

## 📓 JUPYTER COMMANDS

### Start Jupyter Notebook
```bash
jupyter notebook
```

### Start Jupyter Lab
```bash
jupyter lab
```

### Convert Notebook to HTML
```bash
jupyter nbconvert --to html Titanic_Analysis.ipynb
```

### Convert Notebook to Python Script
```bash
jupyter nbconvert --to script Titanic_Analysis.ipynb
```

---

## 🔧 TROUBLESHOOTING COMMANDS

### Reinstall All Packages
```bash
pip uninstall -r requirements.txt -y
pip install -r requirements.txt
```

### Clear Python Cache
```bash
# Windows
del /s /q __pycache__\*.pyc

# macOS/Linux
find . -type d -name "__pycache__" -exec rm -rf {} +
```

### Fix Streamlit Issues
```bash
pip uninstall streamlit
pip install streamlit
streamlit cache clear
```

### Check for Missing Dependencies
```bash
python -m pip check
```

---

## 📊 DATA COMMANDS

### View First Few Rows
```python
python -c "import pandas as pd; print(pd.read_csv('raw/train.csv').head())"
```

### Check Data Shape
```python
python -c "import pandas as pd; df = pd.read_csv('raw/train.csv'); print(f'Shape: {df.shape}')"
```

### Check Missing Values
```python
python -c "import pandas as pd; df = pd.read_csv('raw/train.csv'); print(df.isnull().sum())"
```

### Get Dataset Statistics
```python
python -c "import pandas as pd; print(pd.read_csv('raw/train.csv').describe())"
```

---

## 🎨 VISUALIZATION COMMANDS

### Open HTML Report
```bash
# Windows
start reports\model_comparison.html

# macOS
open reports/model_comparison.html

# Linux
xdg-open reports/model_comparison.html
```

### View All Reports
```bash
# Windows
start reports\

# macOS
open reports/

# Linux
xdg-open reports/
```

---

## 🚢 GIT COMMANDS (For Version Control)

### Initialize Git Repository
```bash
git init
```

### Add All Files
```bash
git add .
```

### Commit Changes
```bash
git commit -m "Initial commit: Titanic Survival Prediction project"
```

### Create .gitignore
```bash
# Already created in the project!
```

### Check Status
```bash
git status
```

### View Commit History
```bash
git log --oneline
```

---

## 📦 EXPORT COMMANDS

### Export Model Predictions
```python
python -c "
import pandas as pd
import joblib
import config

# Load model and data
model = joblib.load(config.BEST_MODEL_FILE)['model']
X_test = pd.read_csv(config.PROCESSED_DATA_DIR / 'X_test.csv')
test_ids = pd.read_csv(config.PROCESSED_DATA_DIR / 'test_ids.csv')

# Generate predictions
predictions = model.predict(X_test)

# Save submission file
submission = pd.DataFrame({
    'PassengerId': test_ids['PassengerId'],
    'Survived': predictions
})
submission.to_csv('submission.csv', index=False)
print('Submission file created!')
"
```

---

## 🎯 QUICK WORKFLOWS

### Full Pipeline (Start to Finish)
```bash
# 1. Setup
pip install -r requirements.txt

# 2. Run pipeline
python run_pipeline.py

# 3. Launch app
streamlit run app.py
```

### Development Workflow
```bash
# 1. Make changes to code
# Edit files in your IDE

# 2. Test preprocessing
python preprocessing.py

# 3. Test training
python train_models.py

# 4. Test in UI
streamlit run app.py
```

### Analysis Workflow
```bash
# 1. Start notebook
jupyter notebook Titanic_Analysis.ipynb

# 2. Run cells interactively

# 3. Export results
# Use Jupyter's export features
```

---

## 💡 USEFUL ALIASES (Optional)

Add these to your shell profile for quick access:

```bash
# Bash/Zsh (~/.bashrc or ~/.zshrc)
alias titanic-run="python run_pipeline.py"
alias titanic-app="streamlit run app.py"
alias titanic-notebook="jupyter notebook Titanic_Analysis.ipynb"
alias titanic-train="python train_models.py"
alias titanic-prep="python preprocessing.py"
```

---

## 🆘 EMERGENCY COMMANDS

### Kill Streamlit Process
```bash
# Windows
taskkill /F /IM streamlit.exe

# macOS/Linux
pkill -f streamlit
```

### Force Stop Jupyter
```bash
# Windows
taskkill /F /IM jupyter-notebook.exe

# macOS/Linux
pkill -f jupyter
```

### Reset Everything
```bash
# Delete generated files
# Then run pipeline again
python run_pipeline.py
```

---

## 📱 MOBILE/REMOTE ACCESS

### Run Streamlit for Network Access
```bash
streamlit run app.py --server.address 0.0.0.0
```
Then access from other devices on your network at `http://YOUR_IP:8501`

---

## ✅ VERIFICATION COMMANDS

### Verify Installation
```bash
python -c "
try:
    import pandas
    import numpy
    import sklearn
    import plotly
    import streamlit
    import shap
    import lime
    print('✅ All packages installed successfully!')
except ImportError as e:
    print(f'❌ Missing package: {e}')
"
```

### Verify Files
```bash
python -c "
import os
files = ['config.py', 'preprocessing.py', 'train_models.py', 'explainability.py', 'app.py']
for f in files:
    status = '✅' if os.path.exists(f) else '❌'
    print(f'{status} {f}')
"
```

---

## 🎓 LEARNING COMMANDS

### Get Help for Any Module
```python
python -c "import preprocessing; help(preprocessing)"
```

### View Module Contents
```python
python -c "import config; print(dir(config))"
```

### Check Function Signature
```python
python -c "from preprocessing import TitanicDataProcessor; help(TitanicDataProcessor.process)"
```

---

## 📊 PERFORMANCE COMMANDS

### Time Preprocessing
```bash
python -c "import time; from preprocessing import load_and_preprocess_data; start = time.time(); load_and_preprocess_data(); print(f'Time: {time.time()-start:.2f}s')"
```

### Profile Memory Usage
```python
pip install memory_profiler
python -m memory_profiler preprocessing.py
```

---

**📌 Bookmark this file for quick reference!**

**Need help?** Check README.md or QUICKSTART.md for more detailed information.
