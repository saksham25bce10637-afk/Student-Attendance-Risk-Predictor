# 🎓 Student Attendance Risk Predictor

A Machine Learning project that predicts whether a student is at risk of falling below the **75% attendance threshold** — enabling early intervention before it's too late.

---

## 📌 Problem Statement

In most Indian universities, 75% attendance is mandatory to appear in exams. Many students realize they've crossed the threshold too late to recover. This project uses **Binary Classification** to predict attendance risk early in the semester based on a student's attendance patterns.

- **0 → Safe** (attendance ≥ 75%)
- **1 → At Risk** (attendance < 75%)

---

## 📁 Project Structure

```
student-attendance-risk-predictor/
│
├── generate_dataset.py     # Generates the synthetic attendance dataset
├── train_model.py          # Trains and evaluates ML models
├── attendance_data.csv     # Generated dataset (1500 records)
├── model_results.png       # Confusion matrices and accuracy comparison chart
├── feature_importance.png  # Feature importance chart from Decision Tree
├── project_report.docx     # Full project report
└── README.md               # This file
```

---

## 🗂️ Dataset

Since real student attendance data requires institutional permissions, a **synthetic dataset** was generated using realistic assumptions:

| Feature | Description |
|---|---|
| `student_id` | Unique student identifier |
| `subject` | Subject name (Mathematics, Physics, Programming, AI_ML, English) |
| `total_classes` | Total classes held so far |
| `classes_attended` | Classes attended by the student |
| `attendance_pct` | Attendance percentage |
| `month` | Month of semester (1–5) |
| `day_of_week` | 0 = Monday … 4 = Friday |
| `after_holiday` | 1 if class follows a holiday, else 0 |
| `at_risk` | **Target** — 1 = At Risk, 0 = Safe |

**Dataset size:** 1,500 records (300 students × 5 subjects)

---

## 🤖 Models Used

| Model | Accuracy |
|---|---|
| Logistic Regression | **92.67%** |
| Decision Tree | **93.00%** |

Both models were trained on 80% of data and evaluated on the remaining 20%.

---

## ⚙️ Setup and Installation

### Prerequisites

Make sure you have Python 3.8+ installed.

### Step 1: Clone the repository

```bash
git clone https://github.com/your-username/student-attendance-risk-predictor.git
cd student-attendance-risk-predictor
```

### Step 2: Install dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Step 3: Generate the dataset

```bash
python generate_dataset.py
```

This creates `attendance_data.csv` in the same directory.

### Step 4: Train the models

```bash
python train_model.py
```

This will:
- Load and preprocess the dataset
- Train Logistic Regression and Decision Tree models
- Print accuracy and classification reports
- Save `model_results.png` and `feature_importance.png`
- Run a sample prediction

---

## 📊 Results

### Model Accuracy Comparison
![Model Results](model_results.png)

### Feature Importance
![Feature Importance](feature_importance.png)

---

## 🔍 Sample Prediction

A student who attended **28 out of 40 classes (70%)** was passed through the model:

```
Classes Attended : 28 / 40
Attendance %     : 70%
Prediction       : ⚠️  AT RISK
Confidence       : 89.4%
```

---

## 📚 Key Concepts Applied

- **Supervised Learning** — Binary Classification
- **Logistic Regression** — Linear classifier with probability output
- **Decision Tree** — Rule-based classifier with feature importance
- **Label Encoding** — Converting categorical subject names to numbers
- **Standard Scaling** — Normalizing features for Logistic Regression
- **Train-Test Split** — 80/20 split with stratification
- **Evaluation Metrics** — Accuracy, Precision, Recall, F1-Score, Confusion Matrix

---

## ⚠️ Limitations

- Dataset is synthetic — real-world data may produce different results
- Model does not account for medical leaves or officially sanctioned absences
- Currently a static predictor — does not update predictions dynamically

---

## 🔮 Future Improvements

- Collect real anonymized attendance data from college records
- Add features like time of day, professor, and student year
- Build a simple web interface using Flask or Streamlit
- Send automated alerts to students and faculty

---

## 👤 Author

**[Saksham Biyani]**
VIT Bhopal University
Course: CSA2001 – Fundamentals in AI and ML

---



This project is submitted as part of the BYOP (Bring Your Own Project) capstone activity for academic purposes.
