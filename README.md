# 🦜 Biodiversity Sound Monitor

An end-to-end Machine Learning pipeline and Streamlit dashboard for classifying bird vocalizations and monitoring forest biodiversity.

## 🚀 Setup Instructions

Follow these steps to set up the project on your local machine:

### 1. Prerequisites
Ensure you have **Python 3.8+** installed.

### 2. Create a Virtual Environment
Navigate to the project root directory and run:

**On macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**On Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
Install all the required Python libraries:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🏃‍♂️ How to Run the Project

You can run the project in three different ways:

### Option A: Run the End-to-End Pipeline (Quick Test)
Run the pipeline script. If no real dataset is present, it will automatically generate a mock/synthetic dataset to train a fast baseline model, verify accuracy, and save weights:
```bash
python run_pipeline.py
```

### Option B: Run with Real Kaggle BirdCLEF Data
1. Configure your Kaggle API credentials (either place `kaggle.json` in `~/.kaggle/` or set `KAGGLE_USERNAME` and `KAGGLE_KEY` env variables).
2. Accept the rules for the **BirdCLEF 2026** competition on Kaggle.
3. Download the dataset:
   ```bash
   python download_data.py
   ```
4. Run the pipeline again to preprocess, train, and test on the real dataset:
   ```bash
   python run_pipeline.py
   ```

### Option C: Run the Streamlit Dashboard
Once a trained model is saved in the `models/` directory, launch the interactive biodiversity sound monitor app:
```bash
streamlit run app.py
```
This will open the dashboard in your web browser, allowing you to upload audio files, compute Mel-spectrograms, run predictions, and visualize confidence metrics.

### Option D: Run in Jupyter Notebook (Anaconda & Jupyter)
If you are running the project using **Anaconda** and **Jupyter Notebook**, you can run the entire pipeline interactively:
1. Open Anaconda Prompt or your Terminal.
2. Launch Jupyter Notebook:
   ```bash
   jupyter notebook
   ```
3. Open the **`run_project.ipynb`** file from the Jupyter dashboard.
4. Run the cells step-by-step to install requirements, visualize Mel-spectrograms, train the models, and evaluate results.

