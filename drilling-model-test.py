# === IMPORTS_START ===
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import numpy as np
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('agents/DrillinHoles3Classes_VM3_13112014_71attributes.csv')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Drop specified features
#features_to_drop = ['TimeAccLoz1Dol-moment(x_3)', 'TimeAccLoz1Gor-moment(x_3)', 'TimeAccOsZ-moment(x_3)', 'TimeAccProbka-moment(x_3)', 'TimeMicSignal-moment(x_3)']
#data.drop(columns=features_to_drop, inplace=True)

# Handle outliers by capping
for column in data.columns:
    if column != 'Class':
        q1 = data[column].quantile(0.25)
        q3 = data[column].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        data[column] = np.where(data[column] < lower_bound, lower_bound, data[column])
        data[column] = np.where(data[column] > upper_bound, upper_bound, data[column])
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
X = data.drop('Class', axis=1)
y = data['Class']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# === DATA_SPLITTING_END ===

# === SCALING_START ===
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.ensemble import RandomForestClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
model = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42)
# === HYPERPARAMETERS_END ===

# === MODEL_TRAINING_START ===
model.fit(X_train_scaled, y_train)
# === MODEL_TRAINING_END ===

# === PREDICTION_START ===
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print(f'Model accuracy: {accuracy * 100:.2f}%')