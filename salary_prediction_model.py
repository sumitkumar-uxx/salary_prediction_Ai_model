import pandas as pd 
import numpy as np
from sklearn.preprocessing import LabelEncoder 
from xgboost import XGBRegressor

file = pd.read_csv(r"C:\Users\sumit\OneDrive\Documents\Salary_Data.csv")
frame = pd.DataFrame(file)
print(frame)

label = LabelEncoder()
frame["Gender"] = label.fit_transform(frame["Gender"])
frame["Education Level"] = label.fit_transform(frame["Education Level"])
frame["Job Title"] = label.fit_transform(frame["Job Title"])

# ---- FIX: remove NaN & infinity from salary ----
#before      .....      #after
print(frame)
frame['Salary'] = frame['Salary'].fillna(0)
algo = XGBRegressor()

inputs = frame[["Age","Gender","Education Level","Job Title","Years of Experience"]]
output = frame["Salary"]

algo.fit(inputs, output)

age = float(input("Enter Age: "))
gender = int(input("Enter Gender (numeric): "))
education = int(input("Enter Education Level (numeric): "))
job = int(input("Enter Job Title (numeric): "))
exp = float(input("Enter Years of Experience: "))

getter = algo.predict([[age, gender, education, job, exp]])
print(getter,"$")
