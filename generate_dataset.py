import pandas as pd
import numpy as np
import random

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)

# ── Configuration ──────────────────────────────────────────────
NUM_STUDENTS = 300
SUBJECTS = ['Mathematics', 'Physics', 'Programming', 'AI_ML', 'English']
DAYS_OF_WEEK = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
TOTAL_CLASSES_PER_SUBJECT = 40   # classes held so far this semester

# ── Generate Data ──────────────────────────────────────────────
records = []

for student_id in range(1, NUM_STUDENTS + 1):

    # Each student has a base attendance tendency (some students are regular, some are not)
    base_tendency = np.random.uniform(0.80, 1.0)

    for subject in SUBJECTS:

        total_classes = TOTAL_CLASSES_PER_SUBJECT

        # Day of week effect: students bunk more on Mondays and Fridays
        day_factor = random.choice([0.85, 0.95, 1.0, 0.95, 0.80])  # Mon to Fri

        # After holiday effect: students tend to bunk more after holidays
        after_holiday = random.choice([0, 1])  # 1 = class is after a holiday
        holiday_factor = 0.85 if after_holiday == 1 else 1.0

        # Subject interest effect
        subject_factor = {
            'Mathematics': 0.90,
            'Physics': 0.92,
            'Programming': 0.97,
            'AI_ML': 0.95,
            'English': 0.88
        }[subject]

        # Final attendance probability
        attend_prob = base_tendency * day_factor * holiday_factor * subject_factor
        attend_prob = min(attend_prob, 1.0)  # cap at 100%

        # Simulate classes attended
        classes_attended = np.random.binomial(total_classes, attend_prob)

        # Calculate attendance percentage
        attendance_pct = round((classes_attended / total_classes) * 100, 2)

        # Month of semester (1 = early, 5 = late)
        month = random.randint(1, 5)

        # Day of week (encoded as number for ML)
        day_of_week = random.randint(0, 4)  # 0=Mon, 4=Fri

        # Add noise: some borderline students may or may not be at risk
        # due to factors like medical leave, late enrollment etc.
        noise = np.random.uniform(-5, 5)
        effective_pct = attendance_pct + noise

        # Target: at_risk = 1 if effective attendance < 75%, else 0
        at_risk = 1 if effective_pct < 75 else 0

        records.append({
            'student_id': student_id,
            'subject': subject,
            'total_classes': total_classes,
            'classes_attended': classes_attended,
            'attendance_pct': attendance_pct,
            'month': month,
            'day_of_week': day_of_week,
            'after_holiday': after_holiday,
            'at_risk': at_risk
        })

# ── Save to CSV ────────────────────────────────────────────────
df = pd.DataFrame(records)
df.to_csv('/mnt/user-data/outputs/attendance_data.csv', index=False)

print(f"Dataset created successfully!")
print(f"Total records : {len(df)}")
print(f"At-risk students (per record): {df['at_risk'].sum()} ({round(df['at_risk'].mean()*100, 1)}%)")
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nDataset Info:")
print(df.describe())
