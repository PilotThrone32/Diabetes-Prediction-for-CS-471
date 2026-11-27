#Import tools for reading command-line arguments and working with data
import sys
import numpy as np
import pandas as pd
import warnings

#Import machine-learning tools
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from xgboost import XGBClassifier


#Hide warnings that are not necessary
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

#Set constants so the experiment can be reproduced
SEED, N_ROWS, TARGET = 42, 1000, "Diabetes_012"

def load_data():
    #If a CSV path is provided, load the real dataset
    if len(sys.argv) > 1 and sys.argv[1] != "--demo":
        df = pd.read_csv(sys.argv[1])
    #Create fake data to test code
    else:
        from sklearn.datasets import make_classification
        X, y = make_classification(20000, 21, n_informative=8, n_classes=3,
                                   weights=[.84, .02, .14], random_state=SEED)
        df = pd.DataFrame(X, columns=[f"f{i}" for i in range(21)])
        df["BMI"] = 28 + 6 * df["f0"]
        df[TARGET] = y
        print("*** DEMO MODE: synthetic data, results are NOT meaningful ***\n")
    return df

#Load dataset (real or not)
df = load_data()

#Display Dataset info
print("Full dataset shape:", df.shape)
print("Full class distribution:\n", df[TARGET].value_counts(normalize=True).sort_index().round(4), "\n")

#Select a sample of 1,000 rows
df, _ = train_test_split(df, train_size=N_ROWS, stratify=df[TARGET], random_state=SEED)

#Reset the row numbers after sampling
df = df.reset_index(drop=True)
print("Sample size:", len(df))

#Separate the predictor columns from the target column
X, y = df.drop(columns=TARGET), df[TARGET].astype(int)

#Split the sample into 70% training data and 30% testing data
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
print(f"Train: {len(X_tr)}  Test: {len(X_te)}\n")

#Limit extreme BMI values using thresholds calculated only from training data
if "BMI" in X_tr:
    lo, hi = X_tr["BMI"].quantile([0.01, 0.99])
    X_tr, X_te = X_tr.copy(), X_te.copy()
    X_tr["BMI"], X_te["BMI"] = X_tr["BMI"].clip(lo, hi), X_te["BMI"].clip(lo, hi)

#Create five stratified cross-validation folds
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

#Create a logistic-regression pipeline
lr = Pipeline([("scale", StandardScaler()),
               ("clf", LogisticRegression(solver="saga", max_iter=5000, tol=1e-3, random_state=SEED))])

#Define the logistic-regression settings that GridSearchCV will test
lr_grid = {"clf__C": [0.01, 0.1, 1, 10],
           "clf__l1_ratio": [0, 1],
           "clf__class_weight": [None, "balanced"]}
lr_search = GridSearchCV(lr, lr_grid, cv=cv, scoring="f1_macro", n_jobs=1).fit(X_tr, y_tr) #Test every combination of logistic-regression settings

#Create the base XGBoost model for three-class classification
xgb = XGBClassifier(objective="multi:softprob", num_class=3, eval_metric="mlogloss",
                    random_state=SEED, n_jobs=1)

#Define possible XGBoost hyperparameter values
xgb_dist = {"n_estimators": [100, 200, 300], "max_depth": [2, 3, 4, 6],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "subsample": [0.6, 0.8, 1.0], "colsample_bytree": [0.6, 0.8, 1.0]}
sw_tr = compute_sample_weight("balanced", y_tr) #Give greater weight to examples from less common classes

#Store each trained model search for later evaluation
results = {}

#Tune two XGBoost versions
for name, w in [("XGB (unweighted)", None), ("XGB (balanced weights)", sw_tr)]:
    s = RandomizedSearchCV(xgb, xgb_dist, n_iter=20, cv=cv, scoring="f1_macro",
                           n_jobs=-1, random_state=SEED)  #Randomly test 20 hyperparameter combinations
    s.fit(X_tr, y_tr, **({} if w is None else {"sample_weight": w})) #Add sample weights only for the balanced version
    results[name] = s

#Add the logistic-regression search to the results
results["Logistic Regression"] = lr_search

#Store summary metrics for the final comparison table
rows = []

#Evaluate each model using the test set
for name, s in results.items():
    pred = s.predict(X_te)
    rows.append({"Model": name, "CV macro-F1": round(s.best_score_, 3),
                 "Test accuracy": round(accuracy_score(y_te, pred), 3),
                 "Test macro-F1": round(f1_score(y_te, pred, average="macro"), 3)})
    print(f"=== {name} ===\nBest params: {s.best_params_}")
    print(confusion_matrix(y_te, pred))
    print(classification_report(y_te, pred, labels=[0, 1, 2],
          target_names=["No diabetes", "Prediabetes", "Diabetes"], zero_division=0), "\n")
print(pd.DataFrame(rows).to_string(index=False))
