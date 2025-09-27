from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import CountVectorizer

# Sample dataset (just text-based names for simplicity)
data = ["motherboard", "damaged capacitor", "diaper", "food waste"]
labels = ["recycle","recycle","not_recycle","not_recycle"]

# Convert text into features
vec = CountVectorizer()
X = vec.fit_transform(data)

# Train simple model
model = LogisticRegression()
model.fit(X, labels)

# Test prediction
test_items = ["motherboard", "diaper"]
for item in test_items:
    pred = model.predict(vec.transform([item]))[0]
    print(f"{item} → {pred}")