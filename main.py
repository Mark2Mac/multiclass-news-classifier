import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, MaxAbsScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

# =========================
# Configuration
# =========================

RANDOM_STATE = 7
TEST_SIZE = 0.2

TITLE_MAX_FEATURES = 15000
ARTICLE_MAX_FEATURES = 60000
MIN_DF = 2
MIN_CAT_FREQ = 2

CV_FOLDS = 3
N_JOBS = -1

SVM_MAX_ITER = 5000
LOGREG_MAX_ITER = 4000

np.random.seed(RANDOM_STATE)

# =========================
# Data loading
# =========================

dev_df = pd.read_csv("dataset/development.csv")
eval_df = pd.read_csv("dataset/evaluation.csv")
sample_sub = pd.read_csv("dataset/sample_submission.csv")

ID_COL = sample_sub.columns[0]
PRED_COL = sample_sub.columns[1]
TARGET_COL = "label"

# Basic cleaning
text_cols = ["title", "article"]
dev_df[text_cols] = dev_df[text_cols].fillna("")
eval_df[text_cols] = eval_df[text_cols].fillna("")

# =========================
# Train/Validation split
# =========================

X = dev_df.drop(columns=[TARGET_COL])
y = dev_df[TARGET_COL]

if ID_COL in X.columns:
    X = X.drop(columns=[ID_COL])

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    stratify=y,
    random_state=RANDOM_STATE
)

# =========================
# Preprocessing
# =========================

text_features = ["title", "article"]
cat_features = ["source"]
num_features = ["page_rank"]

title_vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    min_df=MIN_DF,
    max_df=0.95,
    sublinear_tf=True,
    max_features=TITLE_MAX_FEATURES,
    strip_accents="unicode"
)

article_vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    min_df=MIN_DF,
    max_df=0.95,
    sublinear_tf=True,
    max_features=ARTICLE_MAX_FEATURES
)

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=MIN_CAT_FREQ))
])

num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", MaxAbsScaler())
])

preprocessor = ColumnTransformer(
    transformers=[
        ("title_tfidf", title_vectorizer, text_features[0]),
        ("article_tfidf", article_vectorizer, text_features[1]),
        ("categorical", cat_pipeline, cat_features),
        ("numerical", num_pipeline, num_features)
    ],
    remainder="drop"
)

# =========================
# Model training
# =========================

svm_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LinearSVC(random_state=RANDOM_STATE, max_iter=SVM_MAX_ITER))
])

lr_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(random_state=RANDOM_STATE, max_iter=LOGREG_MAX_ITER))
])

cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

svm_grid = GridSearchCV(
    svm_pipeline,
    param_grid={
        "model__C": [0.1, 1, 10],
        "model__class_weight": ["balanced"]
    },
    scoring="f1_macro",
    cv=cv,
    n_jobs=N_JOBS
)

lr_grid = GridSearchCV(
    lr_pipeline,
    param_grid={
        "model__C": [0.1, 1, 10],
        "model__class_weight": ["balanced"],
        "model__solver": ["lbfgs"]
    },
    scoring="f1_macro",
    cv=cv,
    n_jobs=N_JOBS
)

print("Training Linear SVM...")
svm_grid.fit(X_train, y_train)

print("Training Logistic Regression...")
lr_grid.fit(X_train, y_train)

svm_val_f1 = f1_score(y_val, svm_grid.best_estimator_.predict(X_val), average="macro")
lr_val_f1 = f1_score(y_val, lr_grid.best_estimator_.predict(X_val), average="macro")

if svm_val_f1 > lr_val_f1:
    best_model = svm_grid.best_estimator_
    print("Selected: Linear SVM")
else:
    best_model = lr_grid.best_estimator_
    print("Selected: Logistic Regression")

# =========================
# Final training & submission
# =========================

X_full = dev_df.drop(columns=[TARGET_COL])
y_full = dev_df[TARGET_COL]

if ID_COL in X_full.columns:
    X_full = X_full.drop(columns=[ID_COL])

best_model.fit(X_full, y_full)

X_eval = eval_df.copy()
if ID_COL in X_eval.columns:
    X_eval = X_eval.drop(columns=[ID_COL])

predictions = best_model.predict(X_eval)

submission_df = sample_sub.copy()
submission_df[PRED_COL] = predictions
submission_df.to_csv("submission.csv", index=False)

print("Submission saved: submission.csv")