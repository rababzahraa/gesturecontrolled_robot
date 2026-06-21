import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import pickle
import glob
import matplotlib.pyplot as plt

# --------------------------------------------------------
# Gesture to numeric label mapping (DO NOT CHANGE ORDER)
# --------------------------------------------------------
gesture_map = {
    "forward": 0,
    "backward": 1,
    "left": 2,
    "right": 3,
    "stop": 4
}

data = []
labels = []

print("Loading gesture CSV files...\n")

for gesture, label in gesture_map.items():
    files = glob.glob(f"{gesture}.csv")
    if not files:
        print(f"⚠️ Warning: {gesture}.csv not found")
        continue

    count_for_gesture = 0
    for file in files:
        df = pd.read_csv(file, header=None)

        for row in df.values:
            if len(row) == 63:
                data.append(row)
                labels.append(label)
                count_for_gesture += 1

    print(f"  {gesture:<10} → {count_for_gesture} samples loaded")

print(f"\nTotal samples: {len(data)}\n")

if len(data) == 0:
    print("❌ No data found. Check your CSV files exist in this folder.")
    exit()

# --------------------------------------------------------
# Split dataset
# --------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    data, labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples : {len(X_test)}\n")

# --------------------------------------------------------
# Train model
# --------------------------------------------------------
print("Training RandomForestClassifier...")
model = RandomForestClassifier(
    n_estimators=150,
    random_state=42
)
model.fit(X_train, y_train)
print("✅ Training complete.\n")

# --------------------------------------------------------
# Evaluate
# --------------------------------------------------------
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=["FORWARD", "BACKWARD", "LEFT", "RIGHT", "STOP"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# --------------------------------------------------------
# FIX: Save model FIRST — before showing any plot.
# This guarantees the .pkl file is written to disk
# regardless of what happens with the matplotlib window
# afterward (closed late, doesn't render, terminal closed, etc).
# --------------------------------------------------------
with open("gesture_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\n✅ Model saved as gesture_model.pkl")

# --------------------------------------------------------
# Plot confusion matrix
# Moved to the END since plt.show() blocks/pauses the script
# until you manually close the popup window. Everything
# important (training + saving) now happens BEFORE this point.
# --------------------------------------------------------
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["FORWARD", "BACKWARD", "LEFT", "RIGHT", "STOP"]
)

disp.plot(cmap="Blues")
plt.title("Confusion Matrix for Hand Gesture Classification")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
print("✅ Confusion matrix saved as confusion_matrix.png")

print("\n👉 Close the popup window to finish the script.")
plt.show()
