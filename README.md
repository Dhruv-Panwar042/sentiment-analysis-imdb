# 🎬 Sentiment Analysis on IMDB Movie Reviews

A end-to-end NLP project that classifies movie reviews as **Positive** or **Negative** using Machine Learning and Deep Learning approaches, with an interactive web app built using Streamlit.

---

## 📌 Project Overview

This project trains a sentiment analysis model on 50,000 IMDB movie reviews and compares two approaches:
- **Classical ML:** TF-IDF + Logistic Regression
- **Deep Learning:** DistilBERT (HuggingFace Transformers)

---

## 🖥️ Live Demo

![App Screenshot](screenshot.png)

---

## 🧠 What I Built

- Cleaned and preprocessed 50,000 raw movie reviews
- Extracted features using TF-IDF (50k features, bigrams)
- Trained a Logistic Regression classifier achieving **~88% accuracy**
- Benchmarked against **DistilBERT** to compare classical vs deep learning
- Built an interactive web app using **Streamlit**

---

## 📂 Project Structure
sentiment-analysis-imdb/
│
├── Sentiment_Analysis.ipynb   # Full notebook walkthrough
├── app.py                     # Streamlit web app
├── requirements.txt           # Dependencies
└── README.md                  # Project documentation

---

## ⚙️ Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core language |
| HuggingFace Datasets | Loading IMDB dataset |
| scikit-learn | TF-IDF + Logistic Regression |
| HuggingFace Transformers | DistilBERT model |
| Streamlit | Web app |
| Matplotlib / Seaborn | Visualizations |
| WordCloud | EDA visualizations |

---

## 📊 Results

| Model | Accuracy |
|---|---|
| Logistic Regression (TF-IDF) | ~88% |
| DistilBERT (HuggingFace) | ~92% |


- Built an end-to-end NLP pipeline to classify 50,000 IMDB movie reviews as positive/negative
- Applied TF-IDF feature extraction with bigrams, achieving 88% accuracy using Logistic Regression
- Benchmarked against DistilBERT (HuggingFace Transformers) to compare classical vs deep learning
- Deployed an interactive web app using Streamlit with real-time prediction and confidence scores

---

## 👤 Author

**Dhruv Panwar**  
[GitHub](https://github.com/Dhruv-Panwar042)