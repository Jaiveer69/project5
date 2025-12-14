import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score,confusion_matrix,classification_report,mean_squared_error,r2_score)
import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

# VISUAL SETTINGS
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (8,5)

#DATA PREPROCESSING
print("DATA PREPROCESSING")
df = pd.read_csv("C:\\Users\\hp\\OneDrive\\Desktop\\PLACES__Local_Data_for_Better_Health__County_Data__2025.csv")

#Removing unnecessary columns(cleaning)
print(df.describe())
print(df.info())
df = df.drop(columns=[
    'Year','DataSource','Data_Value_Unit','Data_Value_Type',
    'Data_Value_Footnote_Symbol','Data_Value_Footnote',
    'CategoryID','MeasureId','DataValueTypeID',
    'Short_Question_Text','Geolocation',
    'Low_Confidence_Limit','High_Confidence_Limit'])

# Convert LONG to WIDE
df = df.pivot_table(
    index=['LocationID','StateAbbr','LocationName','TotalPopulation','TotalPop18plus'],
    columns='Measure',
    values='Data_Value').reset_index()
print("Dataset Shape after pivot:", df.shape)
measure_cols = df.columns[5:]
# Handle missing values (MEAN – same as your earlier codes)
imputer = SimpleImputer(strategy='mean')
df[measure_cols] = imputer.fit_transform(df[measure_cols])

# CLASSIFICATION (STROKE RISK)
print("\nCLASSIFICATION")
# binary target
median_stroke = df['Stroke among adults'].median()
df['High_Stroke_Risk'] = (df['Stroke among adults'] > median_stroke).astype(int)
X = df[measure_cols].drop(columns=['Stroke among adults'])
y = df['High_Stroke_Risk']

# Normalization
scaler = MinMaxScaler()
X = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Logistic Regression
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)
log_pred = log_model.predict(X_test)
print("\nLogistic Regression Report:-")
print(classification_report(y_test, log_pred))

# Decision Tree
dt = DecisionTreeClassifier(max_depth=5, random_state=42)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)
print("\nDecision Tree Accuracy:", accuracy_score(y_test, dt_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, dt_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Decision Tree – Stroke Risk")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# REGRESSION (DEPRESSION)
print("\n REGRESSION")
X_reg = df[
    [
        'Frequent mental distress among adults',
        'Lack of social and emotional support among adults',
        'Fair or poor self-rated health status among adults'
    ]
]
y_reg = df['Depression among adults']

# Normalize regression features
X_reg = pd.DataFrame(
    scaler.fit_transform(X_reg),
    columns=X_reg.columns
)
Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)
lr = LinearRegression()
lr.fit(Xr_train, yr_train)
yr_pred = lr.predict(Xr_test)
print("MSE:", mean_squared_error(yr_test, yr_pred))
print("R2 Score:", r2_score(yr_test, yr_pred))

# Regression plot
plt.scatter(yr_test, yr_pred, color="green", alpha=0.6)
plt.plot(
    [yr_test.min(), yr_test.max()],
    [yr_test.min(), yr_test.max()],
    'r--'
)
plt.xlabel("Actual Depression %")
plt.ylabel("Predicted Depression %")
plt.title("Linear Regression: Depression")
plt.show()

# K-MEANS CLUSTERING
print("\nCLUSTERING")
cluster_features = [
    'Binge drinking among adults',
    'Current cigarette smoking among adults',
    'No leisure-time physical activity among adults',
    'Obesity among adults',
    'Short sleep duration among adults'
]
X_cluster = df[cluster_features]
X_cluster = scaler.fit_transform(X_cluster)
# Elbow method
wcss = []
for k in range(1, 11):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_cluster)
    wcss.append(km.inertia_)
plt.plot(range(1,11), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("K")
plt.ylabel("WCSS")
plt.show()
# Final KMeans
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_cluster)

#PCA + RANDOM FOREST
print("\nPCA + RANDOM FOREST")
X_pca = df[measure_cols].drop(columns=['Stroke among adults'])
X_pca = scaler.fit_transform(X_pca)
pca = PCA(n_components=10)
X_pca = pca.fit_transform(X_pca)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_pca, y)
rf_pred = rf.predict(X_pca)
print("Random Forest Accuracy:", accuracy_score(y, rf_pred))
print("\nTHANK YOU")
