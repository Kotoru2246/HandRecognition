import numpy as np
from sklearn.model_selection import train_test_split

dataset = 'model/keypoint_classifier/keypoint.csv'

# Dataset reading
X_dataset = np.loadtxt(dataset, delimiter=',', dtype='float32', usecols=list(range(1, (21 * 2) + 1)))
y_dataset = np.loadtxt(dataset, delimiter=',', dtype='int32', usecols=(0))

print("X_dataset shape:", X_dataset.shape)
print("y_dataset shape:", y_dataset.shape)
print("y_dataset unique:", np.unique(y_dataset))
print("Has NaN in X_dataset:", np.isnan(X_dataset).any())
print("Has inf in X_dataset:", np.isinf(X_dataset).any())
print("X_dataset dtype:", X_dataset.dtype)
print("y_dataset dtype:", y_dataset.dtype)

X_train, X_test, y_train, y_test = train_test_split(X_dataset, y_dataset, train_size=0.75, random_state=42)

print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)
print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)
