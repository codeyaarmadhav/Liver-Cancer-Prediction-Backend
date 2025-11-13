"""
compare_results.py
-------------------
Standalone script to evaluate and compare Fuzzy Liver Model predictions
against the ILPD dataset results.

Outputs:
1. Formatted table of comparison (printed)
2. Saves full result as 'Comparison_Results.csv'
3. Prints model Accuracy, Sensitivity, Specificity, TP, TN, FP, FN
"""

import numpy as np
import pandas as pd
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from tabulate import tabulate
from sklearn.metrics import confusion_matrix

# ----------------------------------------------------
# 1. FUZZY SYSTEM DEFINITION (must match backend)
# ----------------------------------------------------

# Define fuzzy inputs and output
Age = ctrl.Antecedent(np.linspace(0, 90, 91), 'Age')
Gender = ctrl.Antecedent(np.linspace(0, 1, 2), 'Gender')
TB = ctrl.Antecedent(np.linspace(0, 16, 33), 'Total_Bilirubin')
DB = ctrl.Antecedent(np.linspace(0, 7, 15), 'Direct_Bilirubin')
Alkphos = ctrl.Antecedent(np.linspace(0, 400, 41), 'Alkphos')
Sgpt = ctrl.Antecedent(np.linspace(0, 300, 31), 'Sgpt')
Sgot = ctrl.Antecedent(np.linspace(0, 300, 31), 'Sgot')
TP = ctrl.Antecedent(np.linspace(0, 10.1, 102), 'Total_Protein')
ALB = ctrl.Antecedent(np.linspace(0, 6.1, 62), 'Albumin')
AGR = ctrl.Antecedent(np.linspace(0, 3.1, 32), 'A_G_Ratio')
Risk = ctrl.Consequent(np.linspace(0, 1.0, 101), 'Risk')

# Membership functions
Age['young'] = fuzz.trapmf(Age.universe, [0, 0, 30, 40])
Age['middle'] = fuzz.trimf(Age.universe, [35, 50, 65])
Age['old'] = fuzz.trapmf(Age.universe, [60, 75, 90, 90])
Gender['female'] = fuzz.trimf(Gender.universe, [0, 0, 0.5])
Gender['male'] = fuzz.trimf(Gender.universe, [0.5, 1, 1])
TB['normal'] = fuzz.trapmf(TB.universe, [0, 0, 1.0, 2.5])
TB['mild'] = fuzz.trimf(TB.universe, [1.5, 3.5, 5.5])
TB['moderate'] = fuzz.trimf(TB.universe, [4.0, 7.0, 10.0])
TB['severe'] = fuzz.trapmf(TB.universe, [8.0, 13.0, 16, 16])
DB['normal'] = fuzz.trapmf(DB.universe, [0, 0, 0.3, 0.7])
DB['mild'] = fuzz.trimf(DB.universe, [0.5, 1.5, 3.0])
DB['severe'] = fuzz.trapmf(DB.universe, [2.0, 4.0, 7, 7])
Alkphos['normal'] = fuzz.trapmf(Alkphos.universe, [0, 0, 100, 200])
Alkphos['high'] = fuzz.trimf(Alkphos.universe, [150, 300, 400])
Sgpt['normal'] = fuzz.trapmf(Sgpt.universe, [0, 0, 40, 70])
Sgpt['high'] = fuzz.trimf(Sgpt.universe, [50, 120, 200])
Sgot['normal'] = fuzz.trapmf(Sgot.universe, [0, 0, 40, 70])
Sgot['high'] = fuzz.trimf(Sgot.universe, [50, 120, 200])
TP['low'] = fuzz.trapmf(TP.universe, [0, 0, 5.5, 6.5])
TP['normal'] = fuzz.trimf(TP.universe, [6.0, 7.5, 9.0])
ALB['low'] = fuzz.trapmf(ALB.universe, [0, 0, 3.0, 3.5])
ALB['normal'] = fuzz.trimf(ALB.universe, [3.0, 4.5, 6.1])
AGR['low'] = fuzz.trimf(AGR.universe, [0.7, 0.9, 1.1])
AGR['normal'] = fuzz.trimf(AGR.universe, [1.0, 1.5, 2.0])
Risk['low'] = fuzz.trapmf(Risk.universe, [0, 0, 0.25, 0.45])
Risk['medium'] = fuzz.trimf(Risk.universe, [0.4, 0.6, 0.8])
Risk['high'] = fuzz.trapmf(Risk.universe, [0.7, 0.9, 1, 1])

# Define fuzzy rules (same as backend)
rules = [
    ctrl.Rule(TB['severe'] | Sgpt['high'] | Sgot['high'], Risk['high']),
    ctrl.Rule(AGR['low'] & ALB['low'], Risk['high']),
    ctrl.Rule(Age['old'] & (TB['moderate'] | Sgpt['high']), Risk['high']),
    ctrl.Rule(ALB['normal'] & TB['moderate'], Risk['medium']),
    ctrl.Rule(TB['normal'] & Sgot['normal'] & ALB['normal'], Risk['low']),
]

# Build system
risk_ctrl = ctrl.ControlSystem(rules)

# ----------------------------------------------------
# 2. LOAD DATASET AND COMPUTE PREDICTIONS
# ----------------------------------------------------
df = pd.read_csv("Indian_Liver_Patient_Modified.csv")
df.columns = [c.strip().replace(' ', '_') for c in df.columns]
df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})
df = df.dropna()

our_results = []
actual = []

print("\n🔍 Computing fuzzy results, please wait...\n")

for _, row in df.iterrows():
    sim = ctrl.ControlSystemSimulation(risk_ctrl)
    sim.input['Age'] = row['Age']
    sim.input['Gender'] = row['Gender']
    sim.input['Total_Bilirubin'] = row['Total_Bilirubin']
    sim.input['Direct_Bilirubin'] = row['Direct_Bilirubin']
    sim.input['Alkphos'] = row['Alkphos']
    sim.input['Sgpt'] = row['Sgpt']
    sim.input['Sgot'] = row['Sgot']
    sim.input['Total_Protein'] = row['Total_Protein']
    sim.input['Albumin'] = row['Albumin']
    sim.input['A_G_Ratio'] = row['A_G_Ratio']
    sim.compute()
    our_results.append(round(sim.output['Risk'], 4))
    actual.append(int(row['Class']))

df["Our_Result"] = our_results
df["DB_Result"] = actual

# ----------------------------------------------------
# 3. EVALUATION METRICS
# ----------------------------------------------------
threshold = 0.35  # Lower threshold for sensitivity
y_true = np.array(actual)
y_pred = np.array([1 if r >= threshold else 0 for r in our_results])

tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
accuracy = (tp + tn) / (tp + tn + fp + fn) * 100
sensitivity = (tp / (tp + fn) * 100) if (tp + fn) > 0 else 0
specificity = (tn / (tn + fp) * 100) if (tn + fp) > 0 else 0

# ----------------------------------------------------
# 4. DISPLAY TABLE AND METRICS
# ----------------------------------------------------
print("\n=== SAMPLE COMPARISON TABLE ===")
print(tabulate(df.head(10)[["Age","Gender","Total_Bilirubin","Direct_Bilirubin",
                            "Alkphos","Sgpt","Sgot","Total_Protein","Albumin","A_G_Ratio",
                            "Our_Result","DB_Result"]],
               headers='keys', tablefmt='fancy_grid'))

print("\n=== MODEL PERFORMANCE ===")
print(f"✅ Accuracy:     {accuracy:.2f}%")
print(f"📈 Sensitivity:  {sensitivity:.2f}%")
print(f"🧩 Specificity:  {specificity:.2f}%")
print(f"TP={tp}, TN={tn}, FP={fp}, FN={fn}")
print(f"Total Samples: {len(df)}")

# Save results
df.to_csv("Comparison_Results.csv", index=False)
print("\n📁 Saved full comparison to 'Comparison_Results.csv'")
