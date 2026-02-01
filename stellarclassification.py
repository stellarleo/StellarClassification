#Imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

#Load Dataset
stellar_classification = pd.read_csv('star_classification.csv')
print("Dataset loaded successfully")
print(stellar_classification.shape)

#Data Cleaning & Selection

#[u,g,r,i,z and red shift have photo properties] 
#[the rest of the labels are properties of the instrument used to scan the object, so we exclude them as we do not need the information for the purpose of this project]
features = ['u', 'g', 'r', 'i', 'z', 'redshift']
target = 'class'

stellar_classification = stellar_classification[features + [target]]

print("Class value info:")
missing_values = stellar_classification.isnull().sum()
print(missing_values)
class_values = stellar_classification["class"].value_counts()
print(class_values)

#graphical representation
stellar_classification["class"]=["Galaxy" if i == "GALAXY" else "Star" if i == "STAR" else "QSO" for i in stellar_classification["class"]]
plt.figure(figsize=(7,7))
sns.countplot(data=stellar_classification,x="class")
plt.show()

#these display a clear imbalance among the class values

# Encode class labels
label_encoder = LabelEncoder()
stellar_classification['class_encoded'] = label_encoder.fit_transform(stellar_classification['class'])

print("Class mapping:", dict(zip(label_encoder.classes_,label_encoder.transform(label_encoder.classes_))))


X = stellar_classification[features].values
y = stellar_classification['class_encoded'].values

# Train-Test Split (Stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

#Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#Handle Class Imbalance
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weights = dict(enumerate(class_weights))

#Model 1: Decision Tree
dt = DecisionTreeClassifier(
    criterion='entropy',
    max_depth=10,
    min_samples_leaf=50,
    class_weight='balanced',
    random_state=42
)

dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)

print("\nDecision Tree Results")
print(confusion_matrix(y_test, dt_pred))
print(classification_report(y_test, dt_pred, target_names=label_encoder.classes_))

#Model 2: Support Vector Machine
svm = SVC(
    kernel='rbf',
    class_weight='balanced',
    random_state=42
)

svm.fit(X_train_scaled, y_train)
svm_pred = svm.predict(X_test_scaled)

print("\nSVM Results")
print(confusion_matrix(y_test, svm_pred))
print(classification_report(y_test, svm_pred, target_names=label_encoder.classes_))

#Model 3: Artificial Neural Network
ann = Sequential([
    Dense(128, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(3, activation='softmax')
])

ann.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history = ann.fit(
    X_train_scaled,
    y_train,
    epochs=30,
    batch_size=512,
    validation_split=0.2,
    class_weight=class_weights,
    verbose=1
)

ann_loss, ann_acc = ann.evaluate(X_test_scaled, y_test, verbose=0)
print(f"\nANN Test Accuracy: {ann_acc * 100:.2f}%")

y_pred_prob = ann.predict(X_test_scaled)

y_pred_ann = np.argmax(y_pred_prob, axis=1)


# Accuracy
ann_accuracy = accuracy_score(y_test, y_pred_ann)

# Confusion Matrix
cm_ann = confusion_matrix(y_test, y_pred_ann)

# Print confusion matrix
print("Confusion Matrix (ANN):\n", cm_ann)

# Classification report
ann_report = classification_report(
    y_test,
    y_pred_ann,
    target_names=label_encoder.classes_,
    output_dict=True
)

# Per-class metrics table
ann_metrics_table = pd.DataFrame(ann_report).transpose()
ann_metrics_table = ann_metrics_table.loc[label_encoder.classes_]

print("ANN – Per Class Metrics")
print(ann_metrics_table[['precision', 'recall', 'f1-score', 'support']])


#Training Curves
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.title('ANN Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training')
plt.plot(history.history['val_loss'], label='Validation')
plt.title('ANN Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid()

plt.show()

#confusion matrices of the algorithms

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

models = {
    "Decision Tree": dt_pred,
    "SVM": svm_pred,
    "ANN": y_pred_ann
}

for ax, (model_name, y_pred) in zip(axes, models.items()):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_,
        ax=ax
    )
    ax.set_title(f"{model_name} Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

plt.tight_layout()
plt.show()

