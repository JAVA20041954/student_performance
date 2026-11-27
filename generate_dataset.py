
import pandas as pd
import numpy as np
import os

np.random.seed(42)

n = 1000

hours = np.random.randint(1, 10, n)
previous = np.random.randint(40, 101, n)
activities = np.random.choice(["Yes", "No"], n)
sleep = np.random.randint(4, 10, n)
papers = np.random.randint(0, 10, n)

activity_score = np.where(activities == "Yes", 5, 0)

performance = (
    2.5 * hours
    + 0.4 * previous
    + 1.5 * sleep
    + 1.2 * papers
    + activity_score
    + np.random.normal(0, 5, n)
)

performance = np.clip(performance / 1.8, 0, 100)

df = pd.DataFrame({
    "Hours_Studied": hours,
    "Previous_Scores": previous,
    "Extracurricular_Activities": activities,
    "Sleep_Hours": sleep,
    "Sample_Question_Papers_Practiced": papers,
    "Performance_Index": performance.round(2)
})

os.makedirs("dataset", exist_ok=True)

df.to_csv("dataset/student_data.csv", index=False)

print("Dataset generated successfully!")
print(df.head())
print("Dataset shape:", df.shape)
