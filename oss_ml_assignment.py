from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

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

# 3. 머신러닝 모델 생성 및 학습
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
model.fit(X_train, y_train)

# 4. 예측
y_pred = model.predict(X_test)

# 5. 정확도 출력
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# 6. 추가 평가 결과 출력
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=data.target_names))
