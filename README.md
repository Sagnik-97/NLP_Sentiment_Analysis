# NLP_Sentiment_Analysis
A sentiment analysis project on product reviews --> Combines lexicon-based sentiment scoring (VADER) with machine learning pipelines (TF-IDF features + Multinomial Naive Bayes and Random Forest). Includes preprocessing with lemmatization, negation handling, word clouds, bigram analysis, and evaluation using Accuracy and Macro-F1.


# Sentiment Analysis of Product Reviews

This project builds an end-to-end NLP pipeline to classify product reviews as **positive, negative, or neutral**.  
It combines **lexicon-based sentiment scoring (VADER)** with **ML models (TF-IDF + classifiers)** and evaluates their performance.

---

## 📌 Project Goal
- Explore product review data.
- Preprocess text (cleaning, lemmatization, stopword handling, negation fixes).
- Generate baseline sentiment scores using **VADER**.
- Build ML pipelines with **TF-IDF features** and two classifiers:
  - Multinomial Naive Bayes (simple baseline)
  - Random Forest (tree-based model)
- Compare models using Accuracy and Macro F1.
- Visualize frequent words, bigrams, and performance metrics.

---

## ⚙️ Steps

### 1. Data Preparation
- Checked dataset shape and missing values.
- Dropped rows with missing `Review`.
- Lowercased all text.
- Combined `Title` + `Review` into a single `Combined` column.

### 2. Exploratory Data Analysis
- Counted star ratings distribution.
- Visualized with a **pie chart** and **bar chart**.

### 3. Lexicon-Based Sentiment (VADER)
- Used **NLTK’s SentimentIntensityAnalyzer** to generate polarity scores.
- Created pseudo-labels:  
  - `pos` if compound > 0  
  - `neg` if compound < -0.3  
  - `neutral` otherwise  
- Encoded labels with `LabelEncoder`.

### 4. Text Preprocessing (for ML path)
- Removed HTML tags, digits, and punctuation.
- Expanded negations (`n't → not`).
- Preserved negations by removing them from stopwords.
- Captured ASCII emoticons (e.g., `:)`) and appended them back.
- Tokenized, POS-tagged, and lemmatized words using WordNet.
- Filtered stopwords.

### 5. Visualization
- Generated **word clouds** for reviews.
- Built **bigram frequency clouds** for positive and negative reviews separately.

### 6. Train/Test Split
- Used `train_test_split` with stratification.
- Training on 80%, testing on 20%.

### 7. Modeling with Pipelines
- Created reusable `run_experiment()` function:
  - Builds a `Pipeline` with `TfidfVectorizer` + classifier.
  - Prints classification report + confusion matrix.
  - Returns Accuracy and Macro-F1.
- Two TF-IDF configs:
  - **Unigrams only**
  - **Unigrams + Bigrams**
- Two classifiers:
  - **MultinomialNB**
  - **RandomForestClassifier**

✅ Ran **4 experiments**:
1. TF-IDF (unigrams) + MultinomialNB  
2. TF-IDF (unigrams) + RandomForest  
3. TF-IDF (uni+bi) + MultinomialNB  
4. TF-IDF (uni+bi) + RandomForest  

### 8. Results Visualization
- Collected metrics into a dictionary.
- Plotted grouped bar chart (Accuracy vs Macro-F1 per model).

---

## 📊 Results

- **MultinomialNB** performed well with TF-IDF features.
- **RandomForest** underperformed on sparse TF-IDF features (expected, but useful comparison).
- Adding bigrams captured short phrases (e.g., “not good”), improving performance slightly.

---

## 🚀 How to Run

1. Clone repo & install dependencies:
   ```bash
   pip install -r requirements.txt
