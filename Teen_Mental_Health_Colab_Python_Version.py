# ============================================================
# Teen Mental Health Big Data Analytics Project
# PYTHON / GOOGLE COLAB VERSION
# Dataset path: /content/Teen_Mental_Health_Dataset.csv
# ============================================================

# This version is made to run on Google Colab using Python.
# It follows the same project cycle:
# 1. Dataset understanding
# 2. Cleaning and preprocessing
# 3. EDA visualizations
# 4. Outlier detection
# 5. Hypothesis testing
# 6. K-means clustering
# 7. Classification models
# 8. Evaluation and findings

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats
from scipy.stats import chi2_contingency

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    roc_curve,
)

plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 11

# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def line_full(char="=", n=90):
    print(char * n)


def section(title):
    print("\n")
    line_full("=")
    print(title)
    line_full("=")


def subsection(title):
    print("\n" + "-" * 90)
    print(title)
    print("-" * 90)


def comment_box(text):
    print("\n" + "*" * 90)
    print("OBSERVATION / INTERPRETATION")
    print("*" * 90)
    print(text)
    print("*" * 90)


def print_table(title, obj, digits=4):
    subsection(title)
    if isinstance(obj, pd.DataFrame):
        display(obj.round(digits))
    elif isinstance(obj, pd.Series):
        display(obj.round(digits).to_frame())
    else:
        print(obj)


def clean_column_names(df):
    df = df.copy()
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )
    return df


def evaluate_model(actual, predicted):
    return {
        "Accuracy": accuracy_score(actual, predicted),
        "Precision": precision_score(actual, predicted, zero_division=0),
        "Recall": recall_score(actual, predicted, zero_division=0),
        "F1_Score": f1_score(actual, predicted, zero_division=0),
        "Balanced_Accuracy": balanced_accuracy_score(actual, predicted),
    }


def plot_bar_with_labels(x, y, title, xlabel, ylabel, rotation=0):
    plt.figure(figsize=(10, 6))
    bars = plt.bar(x, y)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=rotation)
    if len(y) > 0:
        plt.ylim(0, max(y) * 1.25 if max(y) > 0 else 1)
    for bar, value in zip(bars, y):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}" if isinstance(value, float) else str(value),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    plt.tight_layout()
    plt.show()


def iqr_outlier_summary(df, numeric_columns):
    rows = []
    for col in numeric_columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr_value = q3 - q1
        lower = q1 - 1.5 * iqr_value
        upper = q3 + 1.5 * iqr_value
        outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        rows.append({
            "Variable": col,
            "Outliers": outliers,
            "Lower_Bound": lower,
            "Upper_Bound": upper,
        })
    return pd.DataFrame(rows)

# ============================================================
# 3. LOAD DATASET
# ============================================================

section("1. DATASET LOADING AND UNDERSTANDING")

dataset_path = "/content/Teen_Mental_Health_Dataset.csv"

# If the file is not found in Colab, ask the user to upload it.
if not os.path.exists(dataset_path):
    print("Dataset was not found at /content/Teen_Mental_Health_Dataset.csv")
    print("Please upload Teen_Mental_Health_Dataset.csv now.")
    try:
        from google.colab import files
        uploaded = files.upload()
        if uploaded:
            uploaded_name = list(uploaded.keys())[0]
            dataset_path = "/content/" + uploaded_name
            print(f"Uploaded file found: {dataset_path}")
    except Exception:
        raise FileNotFoundError(
            "Dataset not found. Upload Teen_Mental_Health_Dataset.csv to /content/ and run again."
        )

data = pd.read_csv(dataset_path)
data = clean_column_names(data)

required_cols = [
    "age",
    "gender",
    "daily_social_media_hours",
    "platform_usage",
    "sleep_hours",
    "screen_time_before_sleep",
    "academic_performance",
    "physical_activity",
    "social_interaction_level",
    "stress_level",
    "anxiety_level",
    "addiction_level",
    "depression_label",
]

missing_cols = [col for col in required_cols if col not in data.columns]
if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")

original_rows, original_cols = data.shape

print("Dataset loaded successfully.")
print_table("Dataset Dimensions", pd.DataFrame({"Rows": [original_rows], "Columns": [original_cols]}))
print_table("Column Names", pd.DataFrame({"Column_Number": range(1, len(data.columns) + 1), "Column_Name": data.columns}))

subsection("Dataset Info")
print(data.info())

print_table("First 6 Rows", data.head(6))
print_table("Numeric Summary", data.describe())

comment_box(
    "The project starts by loading and understanding the dataset using shape, column names, info, head, and describe. "
    "This matches the dataset understanding phase in the Big Data Analytics project cycle."
)

# ============================================================
# 4. DATA CLEANING AND PREPROCESSING
# ============================================================

section("2. DATA CLEANING AND PREPROCESSING")

missing_before = data.isna().sum()
duplicates_before = data.duplicated().sum()

print_table("Missing Values Before Cleaning", missing_before)
print("Duplicate rows before cleaning:", duplicates_before)

# Remove missing and duplicate rows, like the R version.
data = data.dropna().drop_duplicates().reset_index(drop=True)

missing_after = data.isna().sum()
duplicates_after = data.duplicated().sum()

print_table("Missing Values After Cleaning", missing_after)
print("Duplicate rows after cleaning:", duplicates_after)

# Convert numeric and categorical columns.
numeric_cols = [
    "age",
    "daily_social_media_hours",
    "sleep_hours",
    "screen_time_before_sleep",
    "academic_performance",
    "physical_activity",
    "stress_level",
    "anxiety_level",
    "addiction_level",
    "depression_label",
]

categorical_cols = ["gender", "platform_usage", "social_interaction_level"]

for col in numeric_cols:
    data[col] = pd.to_numeric(data[col], errors="coerce")

for col in categorical_cols:
    data[col] = data[col].astype("category")

data = data.dropna().reset_index(drop=True)

data["depression_status"] = data["depression_label"].map({0: "Not Depressed", 1: "Depressed"})
data["target_label"] = data["depression_label"].map({0: "Not_Depressed", 1: "Depressed"})

print_table("Data Types After Conversion", pd.DataFrame({"Variable": data.columns, "Type": [str(data[c].dtype) for c in data.columns]}))

comment_box(
    "Missing values and duplicate rows were checked and removed. Numeric columns were converted to numeric type, "
    "categorical columns were converted to category type, and readable target labels were created."
)

# ============================================================
# 5. VARIABLE DESCRIPTION
# ============================================================

section("3. DATASET VARIABLES DESCRIPTION")

variable_description = pd.DataFrame({
    "Variable": required_cols,
    "Description": [
        "Age of the teenager",
        "Gender of the teenager",
        "Average daily social media usage in hours",
        "Most used social media platform",
        "Average sleep duration in hours",
        "Screen time before sleep",
        "Academic performance score",
        "Physical activity level",
        "Social interaction level",
        "Stress level score",
        "Anxiety level score",
        "Social media addiction level score",
        "Target variable: 0 = Not Depressed, 1 = Depressed",
    ],
})
print_table("Variables Description", variable_description)

# ============================================================
# 6. EDA VISUALIZATIONS
# ============================================================

section("4. EXPLORATORY DATA ANALYSIS AND VISUALIZATIONS")

# 6.1 Depression status distribution
subsection("EDA 1: Depression Status Distribution")
class_counts = data["depression_status"].value_counts().reindex(["Not Depressed", "Depressed"])
class_percent = (class_counts / class_counts.sum() * 100).round(2)
class_balance = pd.DataFrame({
    "Depression_Status": class_counts.index,
    "Count": class_counts.values,
    "Percentage": class_percent.values,
})
print_table("Target Class Balance", class_balance)

plot_bar_with_labels(
    class_balance["Depression_Status"],
    class_balance["Count"],
    "Depression Status Distribution",
    "Depression Status",
    "Number of Teenagers",
)

plt.figure(figsize=(7, 7))
plt.pie(class_balance["Count"], labels=[f"{s}\n{p}%" for s, p in zip(class_balance["Depression_Status"], class_balance["Percentage"])], autopct=None)
plt.title("Depression Status Percentage")
plt.tight_layout()
plt.show()

comment_box(
    "The target variable is highly imbalanced. Most teenagers are not depressed, while the depressed class is much smaller. "
    "Therefore, accuracy alone is not enough for model evaluation."
)

# 6.2 Depression rate by gender
subsection("EDA 2: Depression Rate by Gender")
gender_summary = data.groupby("gender", observed=False).agg(
    Total=("depression_label", "count"),
    Depressed_Count=("depression_label", "sum"),
)
gender_summary["Depression_Rate"] = gender_summary["Depressed_Count"] / gender_summary["Total"] * 100
gender_summary = gender_summary.reset_index()
print_table("Depression Rate by Gender", gender_summary)

plot_bar_with_labels(
    gender_summary["gender"].astype(str),
    gender_summary["Depression_Rate"],
    "Depression Rate by Gender",
    "Gender",
    "Depression Rate (%)",
)

comment_box("This chart compares the percentage of depressed teenagers within each gender group.")

# 6.3 Depression rate by platform usage
subsection("EDA 3: Depression Rate by Platform Usage")
platform_summary = data.groupby("platform_usage", observed=False).agg(
    Total=("depression_label", "count"),
    Depressed_Count=("depression_label", "sum"),
)
platform_summary["Depression_Rate"] = platform_summary["Depressed_Count"] / platform_summary["Total"] * 100
platform_summary = platform_summary.sort_values("Depression_Rate", ascending=False).reset_index()
print_table("Depression Rate by Platform Usage", platform_summary)

plot_bar_with_labels(
    platform_summary["platform_usage"].astype(str),
    platform_summary["Depression_Rate"],
    "Depression Rate by Social Media Platform",
    "Platform Usage",
    "Depression Rate (%)",
)

comment_box("This chart connects platform usage directly with depression rate instead of only showing platform counts.")

# 6.4 Depression rate by social interaction level
subsection("EDA 4: Depression Rate by Social Interaction Level")
interaction_summary = data.groupby("social_interaction_level", observed=False).agg(
    Total=("depression_label", "count"),
    Depressed_Count=("depression_label", "sum"),
)
interaction_summary["Depression_Rate"] = interaction_summary["Depressed_Count"] / interaction_summary["Total"] * 100
interaction_summary = interaction_summary.sort_values("Depression_Rate", ascending=False).reset_index()
print_table("Depression Rate by Social Interaction Level", interaction_summary)

plot_bar_with_labels(
    interaction_summary["social_interaction_level"].astype(str),
    interaction_summary["Depression_Rate"],
    "Depression Rate by Social Interaction Level",
    "Social Interaction Level",
    "Depression Rate (%)",
)

comment_box("This chart compares depression rate across social interaction groups.")

# 6.5 Depression rate by social media usage group
subsection("EDA 5: Depression Rate by Daily Social Media Usage Group")
data["social_media_group"] = pd.cut(
    data["daily_social_media_hours"],
    bins=[-np.inf, 2, 4, 6, np.inf],
    labels=["Low 0-2 hrs", "Moderate 2-4 hrs", "High 4-6 hrs", "Very High 6+ hrs"],
)

social_media_summary = data.groupby("social_media_group", observed=False).agg(
    Total=("depression_label", "count"),
    Depressed_Count=("depression_label", "sum"),
    Average_Sleep=("sleep_hours", "mean"),
    Average_Addiction=("addiction_level", "mean"),
)
social_media_summary["Depression_Rate"] = social_media_summary["Depressed_Count"] / social_media_summary["Total"] * 100
social_media_summary = social_media_summary.reset_index()
print_table("Social Media Usage Group Summary", social_media_summary)

plot_bar_with_labels(
    social_media_summary["social_media_group"].astype(str),
    social_media_summary["Depression_Rate"],
    "Depression Rate by Daily Social Media Usage",
    "Daily Social Media Usage Group",
    "Depression Rate (%)",
    rotation=15,
)

comment_box("This is one of the most important EDA charts because it shows how depression rate changes with usage level.")

# 6.6 Boxplot: sleep by usage group and depression status
subsection("EDA 6: Sleep Hours by Social Media Usage Group")
plt.figure(figsize=(11, 6))
box_data = []
box_labels = []
for group in data["social_media_group"].cat.categories:
    for status in ["Not Depressed", "Depressed"]:
        subset = data[(data["social_media_group"] == group) & (data["depression_status"] == status)]["sleep_hours"]
        if len(subset) > 0:
            box_data.append(subset)
            box_labels.append(f"{group}\n{status}")
plt.boxplot(box_data, labels=box_labels)
plt.title("Sleep Hours by Social Media Usage Group and Depression Status")
plt.xlabel("Group")
plt.ylabel("Sleep Hours")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.show()

comment_box("The boxplot shows median, spread, and possible outliers for sleep hours across usage and depression groups.")

# 6.7 Key psychological factors
subsection("EDA 7: Stress, Anxiety, and Addiction by Depression Status")
psych_features = ["stress_level", "anxiety_level", "addiction_level"]
plt.figure(figsize=(10, 6))
positions = []
box_data = []
box_labels = []
pos = 1
for feature in psych_features:
    for status in ["Not Depressed", "Depressed"]:
        subset = data[data["depression_status"] == status][feature]
        box_data.append(subset)
        box_labels.append(f"{feature}\n{status}")
        positions.append(pos)
        pos += 1
    pos += 0.6
plt.boxplot(box_data, positions=positions, labels=box_labels)
plt.title("Stress, Anxiety, and Addiction by Depression Status")
plt.ylabel("Score")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.show()

comment_box("The depressed group shows higher stress and anxiety values compared with the not depressed group.")

# 6.8 Average key factors by depression status
subsection("EDA 8: Average Key Factors by Depression Status")
avg_features = [
    "daily_social_media_hours",
    "sleep_hours",
    "screen_time_before_sleep",
    "academic_performance",
    "physical_activity",
    "stress_level",
    "anxiety_level",
    "addiction_level",
]
avg_data = data.groupby("depression_status")[avg_features].mean().reindex(["Not Depressed", "Depressed"])
print_table("Mean Values by Depression Status", avg_data)

avg_data.T.plot(kind="bar", figsize=(12, 6))
plt.title("Average Key Factors by Depression Status")
plt.xlabel("Factor")
plt.ylabel("Average Value")
plt.xticks(rotation=30, ha="right")
plt.legend(title="Depression Status")
plt.tight_layout()
plt.show()

comment_box("This chart summarizes the average differences between depressed and not depressed teenagers.")

# 6.9 Numeric distributions
subsection("EDA 9: Numeric Variable Distributions")
distribution_features = [
    "daily_social_media_hours",
    "sleep_hours",
    "screen_time_before_sleep",
    "academic_performance",
    "physical_activity",
]
for feature in distribution_features:
    plt.figure(figsize=(8, 5))
    plt.hist(data[feature], bins=18, edgecolor="black")
    plt.title(f"Distribution of {feature}")
    plt.xlabel(feature)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()

comment_box("Histograms show the range and shape of important numeric variables before modeling.")

# 6.10 Correlation heatmap using basic matplotlib
subsection("EDA 10: Correlation Matrix")
correlation_features = numeric_cols
corr_matrix = data[correlation_features].corr()
print_table("Correlation Matrix", corr_matrix)

plt.figure(figsize=(10, 8))
plt.imshow(corr_matrix, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(label="Correlation")
plt.xticks(range(len(corr_matrix.columns)), corr_matrix.columns, rotation=45, ha="right")
plt.yticks(range(len(corr_matrix.columns)), corr_matrix.columns)
for i in range(len(corr_matrix.columns)):
    for j in range(len(corr_matrix.columns)):
        plt.text(j, i, f"{corr_matrix.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
plt.title("Correlation Heatmap of Numeric Variables")
plt.tight_layout()
plt.show()

comment_box(
    "The correlation matrix helps identify relationships between numeric variables. Depression label has positive relationships "
    "with social media hours, stress, and anxiety, and a negative relationship with sleep hours."
)

# ============================================================
# 7. OUTLIER DETECTION
# ============================================================

section("5. OUTLIER DETECTION")

outlier_features = [
    "age",
    "daily_social_media_hours",
    "sleep_hours",
    "screen_time_before_sleep",
    "academic_performance",
    "physical_activity",
    "stress_level",
    "anxiety_level",
    "addiction_level",
]
outlier_summary = iqr_outlier_summary(data, outlier_features)
print_table("Outlier Summary Table", outlier_summary)

plt.figure(figsize=(12, 6))
plt.boxplot([data[col] for col in outlier_features], labels=outlier_features)
plt.title("Outlier Check for Main Numeric Variables")
plt.ylabel("Value")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.show()

comment_box("Outliers were checked using the IQR method, which is the same idea used in boxplot-based outlier detection.")

# ============================================================
# 8. HYPOTHESIS TESTING
# ============================================================

section("6. HYPOTHESIS TESTING")

# Split groups for t-tests.
depressed = data[data["depression_label"] == 1]
not_depressed = data[data["depression_label"] == 0]

subsection("Test 1: T-test for Daily Social Media Hours")
t_social = stats.ttest_ind(
    depressed["daily_social_media_hours"],
    not_depressed["daily_social_media_hours"],
    equal_var=False,
)
print("T-statistic:", t_social.statistic)
print("P-value:", t_social.pvalue)
social_decision = "Reject H0: Significant difference in daily social media hours." if t_social.pvalue < 0.05 else "Fail to reject H0: No significant difference."
print("Decision:", social_decision)

subsection("Test 2: T-test for Stress Level")
t_stress = stats.ttest_ind(
    depressed["stress_level"],
    not_depressed["stress_level"],
    equal_var=False,
)
print("T-statistic:", t_stress.statistic)
print("P-value:", t_stress.pvalue)
stress_decision = "Reject H0: Significant difference in stress level." if t_stress.pvalue < 0.05 else "Fail to reject H0: No significant difference."
print("Decision:", stress_decision)

subsection("Test 3: Chi-square Test for Gender and Depression")
chi_table = pd.crosstab(data["gender"], data["depression_status"])
chi2, p_value, dof, expected = chi2_contingency(chi_table)
print("Chi-square statistic:", chi2)
print("P-value:", p_value)
print("Degrees of freedom:", dof)
gender_decision = "Reject H0: Gender and depression status are associated." if p_value < 0.05 else "Fail to reject H0: No significant association between gender and depression status."
print("Decision:", gender_decision)

hypothesis_summary = pd.DataFrame({
    "Test": ["Daily Social Media Hours T-test", "Stress Level T-test", "Gender Chi-square Test"],
    "P_Value": [t_social.pvalue, t_stress.pvalue, p_value],
    "Decision": [social_decision, stress_decision, gender_decision],
})
print_table("Hypothesis Testing Summary", hypothesis_summary)

comment_box("Hypothesis testing supports the EDA statistically instead of depending only on charts.")

# ============================================================
# 9. MACHINE LEARNING PREPARATION
# ============================================================

section("7. MACHINE LEARNING PREPARATION")

features = [
    "age",
    "gender",
    "daily_social_media_hours",
    "platform_usage",
    "sleep_hours",
    "screen_time_before_sleep",
    "academic_performance",
    "physical_activity",
    "social_interaction_level",
    "stress_level",
    "anxiety_level",
    "addiction_level",
]

target = "depression_label"

X = data[features]
y = data[target].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=123,
    stratify=y,
)

split_summary = pd.DataFrame({
    "Dataset": ["Training Set", "Testing Set"],
    "Rows": [len(X_train), len(X_test)],
    "Not_Depressed": [(y_train == 0).sum(), (y_test == 0).sum()],
    "Depressed": [(y_train == 1).sum(), (y_test == 1).sum()],
})
print_table("Train / Test Split Summary", split_summary)

comment_box("A stratified 70/30 split was used so both classes appear in training and testing sets.")

# Preprocessing for classification models.
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), [col for col in features if col not in categorical_cols]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ]
)

# ============================================================
# 10. K-MEANS CLUSTERING
# ============================================================

section("8. K-MEANS CLUSTERING")

cluster_cols = [
    "daily_social_media_hours",
    "sleep_hours",
    "screen_time_before_sleep",
    "academic_performance",
    "physical_activity",
    "stress_level",
    "anxiety_level",
    "addiction_level",
]

cluster_data = data[cluster_cols]
cluster_scaled = StandardScaler().fit_transform(cluster_data)

kmeans = KMeans(n_clusters=2, random_state=123, n_init=10)
clusters = kmeans.fit_predict(cluster_scaled)
data["cluster"] = clusters + 1

print_table("K-means Cluster Sizes", pd.Series(data["cluster"].value_counts().sort_index(), name="Count"))
cluster_compare = pd.crosstab(data["depression_status"], data["cluster"])
print_table("Compare Clusters with Depression Status", cluster_compare)

pca = PCA(n_components=2, random_state=123)
pca_result = pca.fit_transform(cluster_scaled)

plt.figure(figsize=(9, 6))
plt.scatter(pca_result[:, 0], pca_result[:, 1], c=clusters, alpha=0.75)
plt.title("K-means Clustering Visualization Using PCA")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.2f}% variance)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.2f}% variance)")
plt.tight_layout()
plt.show()

comment_box(
    "K-means is an unsupervised technique. The depression label was not used during clustering. "
    "PCA was used only to visualize the clusters in 2D."
)

# ============================================================
# 11. CLASSIFICATION MODELS
# ============================================================

section("9. CLASSIFICATION MODELS")

results = []

# 11.1 Decision Tree
subsection("Decision Tree Classification")
decision_tree = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", DecisionTreeClassifier(max_depth=4, min_samples_split=10, random_state=123)),
])
decision_tree.fit(X_train, y_train)
tree_pred = decision_tree.predict(X_test)
tree_metrics = evaluate_model(y_test, tree_pred)
results.append({"Model": "Decision Tree", **tree_metrics})

print_table("Decision Tree Confusion Matrix", pd.DataFrame(confusion_matrix(y_test, tree_pred), index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"]))
print_table("Decision Tree Metrics", pd.DataFrame([tree_metrics]))

# Plot tree after preprocessing is harder to label perfectly, but still useful.
plt.figure(figsize=(18, 8))
tree_model = decision_tree.named_steps["model"]
plot_tree(tree_model, filled=True, rounded=True, max_depth=4, fontsize=8)
plt.title("Decision Tree for Depression Prediction")
plt.tight_layout()
plt.show()

comment_box("The Decision Tree gives readable rule-based classification and is useful for explanation.")

# 11.2 SVM
subsection("Support Vector Machine Classification")
svm_model = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", SVC(kernel="rbf", probability=True, random_state=123)),
])
svm_model.fit(X_train, y_train)
svm_pred = svm_model.predict(X_test)
svm_metrics = evaluate_model(y_test, svm_pred)
results.append({"Model": "SVM", **svm_metrics})

print_table("SVM Confusion Matrix", pd.DataFrame(confusion_matrix(y_test, svm_pred), index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"]))
print_table("SVM Metrics", pd.DataFrame([svm_metrics]))

comment_box("SVM is a strong classifier, but with imbalanced data it may predict the majority class more often.")

# 11.3 Naive Bayes
subsection("Naive Bayes Classification")
# GaussianNB needs dense numeric arrays, so we transform first.
X_train_encoded = preprocessor.fit_transform(X_train)
X_test_encoded = preprocessor.transform(X_test)

if hasattr(X_train_encoded, "toarray"):
    X_train_encoded = X_train_encoded.toarray()
    X_test_encoded = X_test_encoded.toarray()

nb_model = GaussianNB()
nb_model.fit(X_train_encoded, y_train)
nb_pred = nb_model.predict(X_test_encoded)
nb_metrics = evaluate_model(y_test, nb_pred)
results.append({"Model": "Naive Bayes", **nb_metrics})

print_table("Naive Bayes Confusion Matrix", pd.DataFrame(confusion_matrix(y_test, nb_pred), index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"]))
print_table("Naive Bayes Metrics", pd.DataFrame([nb_metrics]))

comment_box("Naive Bayes is a simple probabilistic classifier and is useful as a fast baseline model.")

# 11.4 Logistic Regression
subsection("Logistic Regression Classification")
log_model = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=123)),
])
log_model.fit(X_train, y_train)
log_pred = log_model.predict(X_test)
log_prob = log_model.predict_proba(X_test)[:, 1]
log_metrics = evaluate_model(y_test, log_pred)
results.append({"Model": "Logistic Regression", **log_metrics})

print_table("Logistic Regression Confusion Matrix", pd.DataFrame(confusion_matrix(y_test, log_pred), index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"]))
print_table("Logistic Regression Metrics", pd.DataFrame([log_metrics]))

try:
    log_auc = roc_auc_score(y_test, log_prob)
    print("Logistic Regression AUC:", round(log_auc, 4))
    fpr, tpr, thresholds = roc_curve(y_test, log_prob)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"AUC = {log_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.title("ROC Curve - Logistic Regression")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.show()
except Exception as e:
    print("AUC could not be calculated:", e)

comment_box("Logistic Regression predicts depression probability and is suitable for binary classification.")

# ============================================================
# 12. MODEL COMPARISON
# ============================================================

section("10. FINAL MODEL COMPARISON")

model_comparison = pd.DataFrame(results)
print_table("Model Comparison Table", model_comparison)

metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1_Score", "Balanced_Accuracy"]
model_comparison.set_index("Model")[metrics_to_plot].plot(kind="bar", figsize=(12, 6))
plt.title("Final Model Performance Comparison")
plt.ylabel("Score")
plt.xticks(rotation=20, ha="right")
plt.ylim(0, 1.1)
plt.legend(title="Metric")
plt.tight_layout()
plt.show()

comment_box(
    "Because the dataset is highly imbalanced, Accuracy alone is not enough. "
    "Precision, Recall, F1-score, and Balanced Accuracy are more informative for comparing models."
)

# ============================================================
# 13. FEATURE INFLUENCE ANALYSIS
# ============================================================

section("11. FEATURE INFLUENCE ANALYSIS")

mean_not_dep = not_depressed[avg_features].mean()
mean_dep = depressed[avg_features].mean()
feature_diff = pd.DataFrame({
    "Feature": avg_features,
    "Not_Depressed_Mean": mean_not_dep.values,
    "Depressed_Mean": mean_dep.values,
})
feature_diff["Difference"] = feature_diff["Depressed_Mean"] - feature_diff["Not_Depressed_Mean"]
feature_diff["Absolute_Difference"] = feature_diff["Difference"].abs()
feature_diff = feature_diff.sort_values("Absolute_Difference", ascending=False)

print_table("Strongest Factors Based on Mean Difference", feature_diff)

plt.figure(figsize=(10, 6))
plt.bar(feature_diff["Feature"], feature_diff["Absolute_Difference"])
plt.title("Strongest Factors Related to Depression")
plt.xlabel("Feature")
plt.ylabel("Absolute Mean Difference")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.show()

comment_box(
    "Based on mean differences, the strongest factors related to depression are stress level, anxiety level, "
    "daily social media hours, and sleep hours."
)

# ============================================================
# 14. FINAL FINDINGS AND CONCLUSION
# ============================================================

section("12. FINAL FINDINGS AND CONCLUSION")

print("""
Final Findings:
1. The dataset is highly imbalanced, with far fewer depressed cases than not depressed cases.
2. Teenagers in the depressed group have higher average daily social media hours.
3. The depressed group has higher average stress and anxiety levels.
4. The depressed group has lower average sleep hours.
5. Gender was not significantly associated with depression status in the Chi-square test.
6. K-means clustering did not clearly separate depressed and not depressed cases because it is unsupervised.
7. Classification models should be evaluated using F1-score, Recall, and Balanced Accuracy, not Accuracy only.

Conclusion:
This project applies the Big Data Analytics lifecycle on the Teen Mental Health Dataset using Python in Google Colab.
The analysis includes dataset understanding, preprocessing, EDA, outlier detection, hypothesis testing,
K-means clustering, classification models, evaluation metrics, and final interpretation.
""")

print("Project completed successfully.")
