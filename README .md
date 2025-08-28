
# Language Classification using Naive Bayes

## 📌 Project Overview
This project implements a **language classification model** using **Naive Bayes**.  
The model takes text data as input and predicts the **language** it belongs to.  

The dataset (`language.csv`) contains labeled text samples in different languages, which are vectorized and trained using **CountVectorizer** and **Multinomial Naive Bayes**.

---

## 🚀 Features
- Preprocessing of text data using **CountVectorizer**  
- Splitting dataset into training and testing sets  
- Training with **Multinomial Naive Bayes**  
- Evaluation of model performance  
- Easily extendable for more languages and datasets  

---

## 🛠️ Tech Stack / Libraries
The following Python libraries are required (see `requirement.txt`):

```txt
pandas
numpy
scikit-learn
```

---

## 📂 Project Structure
```
├── language.csv        # Dataset (text samples with language labels)
├── requirement.txt     # List of dependencies
├── Source.ipynb        # Main Jupyter Notebook with implementation
└── README.md           # Project documentation
```

---

## ⚙️ Installation & Usage
1. Clone this repository:
   ```bash
   git clone https://github.com/SAHILRATHORE/Language-Detection-Model.git
   cd Language-Classification
   ```

2. Install dependencies:
   ```bash
   pip install -r requirement.txt
   ```

3. Open the notebook:
   ```bash
   jupyter notebook Source.ipynb
   ```

---

## 📊 Example Code

### Load Dataset
```python
import pandas as pd

# Load CSV file
data = pd.read_csv("language.csv")
print(data.head())
```

### Preprocess & Split Data
```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split

X = data['Text']   # input text
y = data['Language']   # target label

# Convert text into features
cv = CountVectorizer()
X = cv.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)
```

### Train Model
```python
from sklearn.naive_bayes import MultinomialNB

model = MultinomialNB()
model.fit(X_train, y_train)
```

### Make Predictions
```python
sample = ["Bonjour, comment allez-vous?"]  # Example text
prediction = model.predict(cv.transform(sample))
print("Predicted Language:", prediction[0])
```

### Evaluate Model
```python
print("Accuracy:", model.score(X_test, y_test))
```

---

## 📈 Results
- Achieved good accuracy in detecting languages from short text samples.  
- Model performance depends on dataset size and variety of languages.  

---

## 🔮 Future Improvements
- Add **preprocessing** (stopword removal, stemming, lemmatization).  
- Explore **other ML models** (SVM, Logistic Regression, Random Forest).  
- Deploy as a **Flask/Django web app** with REST API for real-time predictions.  

---

## 👨‍💻 Author
**Sahil Rathore**  
📎 [LinkedIn](https://www.linkedin.com/in/sahil-rathore-641119245) | 🌐 Mail: sahilrathore605@gmail.com  
