# 💬 E-commerce Review Sentiment Analysis (NLP)

Classify customer reviews as positive or negative, and surface the words and departments behind complaints, so product teams know what to fix first.

**Data.** Women's E-Commerce Clothing Reviews: 23,486 real, anonymised reviews with title, text, 1 to 5 star rating and department. The script downloads it automatically.
Ratings 4 to 5 are labelled **positive**, 1 to 2 **negative**. 3-star reviews are held out of training and scored afterwards.

## Approach
1. **Text prep:** merged title and body, lower-cased, stripped punctuation.
2. **Features:** TF-IDF on word unigrams and bigrams, so negations like *"not flattering"* stay together.
3. **Models compared** (5-fold CV, macro-F1, which handles the 88/12 class imbalance): Complement Naive Bayes, Linear SVM, Logistic Regression.
4. **Deployment model:** Logistic Regression. It is within 0.005 F1 of the best model and gives probabilities and readable word weights.
5. **Insights:** extracted the strongest negative and positive terms and ranked departments by predicted complaint rate.

## Results (held-out test set, 3,964 reviews)
| Model | CV macro-F1 |
|---|---|
| Naive Bayes | 0.807 |
| Linear SVM | 0.887 |
| Logistic Regression | 0.882 |

**Test set: macro-F1 0.894, ROC-AUC 0.978, accuracy 95%.** The model catches 87% of negative reviews.

**What drives complaints:** *disappointed, unflattering, cheap, poor, huge, going back*. These point to fit, sizing and fabric quality.
**Highest complaint rates:** the Trend (30%) and Dresses (21%) departments.

![Sentiment drivers](outputs/sentiment_drivers.png)
![Department complaints](outputs/department_complaints.png)

## Run it
```bash
pip install -r requirements.txt
python src/train.py        # trains, evaluates, saves model + charts
streamlit run app.py       # paste any review and get its sentiment
```

**Tech:** Python, pandas, scikit-learn (TF-IDF, Logistic Regression, SVM), matplotlib, Streamlit
