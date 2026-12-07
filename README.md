<p align="center">
  <img src="banner.svg" alt="Detecting Sleep Disorders" width="100%">
</p>

<p align="center">
  <a href="https://git.io/typing-svg">
    <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=20&duration=3000&pause=800&color=7C6CF0&center=true&vCenter=true&width=600&lines=Insomnia%3F+Sleep+Apnea%3F+Or+neither%3F;k-Nearest+Neighbors+%7C+Macro-F1+%E2%89%88+0.86;Try+the+live+Streamlit+app+below" alt="Typing animation">
  </a>
</p>

<p align="center">
  <a href="https://sleep-disorder-detector.streamlit.app"><img src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" alt="Open in Streamlit"></a>
  <img src="https://img.shields.io/badge/python-3.9%2B-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
</p>

---

## About

This project uses machine learning to predict whether a person has **no sleep disorder**, **insomnia**, or **sleep apnea**, based on sleep duration, stress level, BMI, blood pressure, daily steps and more. It includes a full analysis notebook and an interactive **Streamlit web app** where you can try the model yourself.

## Live demo

**Live app:** [sleep-disorder-detector.streamlit.app](https://sleep-disorder-detector.streamlit.app)

<!-- To add a demo animation: record your screen while using the app, save it as demo.gif,
     upload it to this repo, then delete these comment lines so the image below appears. -->
<!-- <p align="center"><img src="demo.gif" alt="App demo" width="85%"></p> -->

Move the sliders in the sidebar and the app instantly shows:

- **The prediction**, with a confidence score
- **Probability bars** for None, Insomnia and Sleep Apnea
- **Why it predicted that**: what the 15 most similar people in the data had
- **A suggested next step**, e.g. "refer for a sleep study"
- **A warning** when the model isn't confident enough

---

## Repository contents

| File | Description |
|---|---|
| `final version project.ipynb` | The full project: data exploration, model training and tuning, evaluation, and a demo |
| `app.py` | The Streamlit web app |
| `requirements.txt` | Python packages the app needs |
| `Sleep_health_and_lifestyle_dataset.csv` | The dataset |
| `banner.svg` | The animated banner at the top of this page |

---

## Setup

<details open>
<summary><b>Option 1: Run the web app on your computer</b></summary>
<br>

**Requirements:** [Python 3.9 or newer](https://www.python.org/downloads/) and [Git](https://git-scm.com/downloads)

```bash
# 1. Clone the repo
git clone https://github.com/404El/Detecting-sleep-disorders-from-sleep-patterns.git
cd Detecting-sleep-disorders-from-sleep-patterns

# 2. (Optional but recommended) create a virtual environment
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

# 3. Install the dependencies
pip install -r requirements.txt

# 4. Launch the app
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`.
</details>

<details>
<summary><b>Option 2: Run the notebook in Google Colab</b></summary>
<br>

1. Open `final version project.ipynb` on GitHub.
2. Click **Open in Colab**, or upload it at [colab.research.google.com](https://colab.research.google.com).
3. Click **Runtime → Run all**. The notebook downloads the dataset itself, so no setup is needed.
</details>

<details>
<summary><b>Option 3: Run the notebook locally</b></summary>
<br>

```bash
pip install numpy pandas matplotlib scikit-learn joblib jupyter
jupyter notebook "final version project.ipynb"
```
</details>

---

## Dependencies

| Package | Used for | Needed by |
|---|---|---|
| `streamlit` | The interactive web app | App |
| `pandas` | Loading and cleaning the data | App and notebook |
| `scikit-learn` | Preprocessing, models, tuning, evaluation | App and notebook |
| `numpy` | Numerical computing | Notebook |
| `matplotlib` | Charts and plots | Notebook |
| `joblib` | Saving the trained model | Notebook |

---

## The data

The **[Sleep Health and Lifestyle Dataset](https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset)** from Kaggle: 374 rows with these features:

`Gender` · `Age` · `Occupation` · `Sleep Duration` · `Quality of Sleep` · `Physical Activity Level` · `Stress Level` · `BMI Category` · `Blood Pressure` · `Heart Rate` · `Daily Steps`

**Target:** `Sleep Disorder`, one of None, Insomnia or Sleep Apnea

**Cleaning steps:**
- Merged "Normal" and "Normal Weight" BMI (same category, two spellings)
- Grouped rare occupations (1–4 people each) into "Other"
- Split blood pressure such as `126/83` into **systolic** and **diastolic** values
- Kept identical people together when splitting train/test data, so the model is never tested on someone it already saw

---

## The model

Every model was trained in a pipeline (scale numbers → one-hot encode categories → select the best features → model) and tuned with grid search and grouped cross-validation.

| Model | Notes |
|---|---|
| Baselines (most frequent, random) | The minimum to beat |
| Logistic Regression | Simple and interpretable |
| **k-Nearest Neighbors** | **Final model**: 15 neighbors, top 14 features |
| SVM, Random Forest, Decision Tree, Gradient Boosting | Compared and tuned |

### Results

| Metric | Score |
|---|---|
| Macro-F1 (main metric) | **≈ 0.86** |
| Accuracy | **89%** |
| Baseline macro-F1 | 0.25–0.30 |

Every tuned model easily beats the baselines. Macro-F1 is the main metric because simply guessing "None" every time already gets 59% accuracy.

---

## Limitations

- **Synthetic data:** the labels weren't diagnosed by a real sleep study, and the 374 rows contain only about 109 unique people.
- **Bias:** the model leans on occupation and gender patterns in this dataset. It misses many atypical cases, such as sleep apnea in men.
- **Not medical advice:** this is a student project for learning, not a diagnostic tool. Please see a doctor about sleep concerns.

---

## Authors

**Eleni Mekonnen** · [@404El](https://github.com/404El)
M.S. Computer Science, Virginia State University
**Joanna Estrada**
M.S. Computer Science, Virginia State University
