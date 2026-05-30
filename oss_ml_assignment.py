from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


# 1. 데이터셋 로드
data = load_breast_cancer()

X = data.data
y = data.target

print("Dataset name: Breast Cancer")
print("Feature shape:", X.shape)
print("Target shape:", y.shape)


# 2. train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Train data shape:", X_train.shape)
print("Test data shape:", X_test.shape)