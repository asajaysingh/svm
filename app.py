import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# Load the dataset
df = pd.read_csv('students.csv')

# input features and Output
X = df[["math", "accounts"]]
y = df["group"]

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# Train the SVM model
model = SVC(kernel='linear')
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)
# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")
print("Classification Report:")
print(classification_report(y_test, y_pred))


# Step 6: Predict New Student
# example student with math score of 85 and accounts score of 90
new_student = [[85, 90]]
predicted_group = model.predict(new_student)
print(f"The predicted group for the new student is: {predicted_group[0]}")
# Step 7: Visualize the Decision Boundary
prediction = model.predict(new_student)

print("\nNew Student Prediction:", prediction[0])

# -----------------------------------
# Step 7: Graph
# -----------------------------------
science = df[df["group"] == "Science"]
commerce = df[df["group"] == "Commerce"]

plt.scatter(
    science["math"],
    science["accounts"],
    label="Science"
)

plt.scatter(
    commerce["math"],
    commerce["accounts"],
    label="Commerce"
)

plt.xlabel("Math Score")
plt.ylabel("Accounts Score")
plt.title("Student Stream Classification using SVM")
plt.legend()
plt.show()




 
