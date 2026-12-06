# EMOTIFY 🧠
### ~ Where Data Meets Your Feelings ~

Emotion classification from text using **TF-IDF** features and **Logistic Regression**.
Type a sentence and EMOTIFY predicts the emotion, shows a confidence score for every
emotion, and plots the results.

## What it does
- Loads a labelled emotion dataset (13 emotion classes) and takes a stratified sample
- Explores the data: class counts, probability density, TF-IDF feature correlation heatmap
- Encodes labels and converts text to TF-IDF vectors (up to 5,000 features)
- Trains a Logistic Regression model and reports train/test accuracy,
  a classification report and a confusion matrix
- Interactive prediction: enter any sentence and get the predicted emotion plus
  per-emotion confidence scores and a bar chart

## Files
| File | Purpose |
|------|---------|
| `emotify_backend.ipynb` | The full pipeline: data, training, evaluation and prediction |
| `requirements.txt` | Python libraries needed |

## Dataset
The notebook expects a CSV named `emotion_sentimen_dataset.csv` with a `text` column
and an `Emotion` column, placed in the same folder as the notebook.

**The dataset is not included in this repo because of its size.**
Download it from: _add the link to where you got the dataset (e.g. Kaggle) here_.

## How to run
```bash
git clone https://github.com/harikaa2507/EMOTIFY.git
cd EMOTIFY
pip install -r requirements.txt
# put emotion_sentimen_dataset.csv in this folder, then:
jupyter notebook emotify_backend.ipynb
```
Run the cells from top to bottom. The last cell asks you to type a sentence.

By default the notebook trains on a 5% stratified sample so it finishes quickly.
Increase `SAMPLE_FRAC` (up to 1.0) to train on more data.

## Results
_Fill in after running the notebook:_

| Metric | Score |
|--------|-------|
| Train accuracy | _xx_ |
| Test accuracy | _xx_ |

![Confusion matrix](04_confusion_matrix.png)

## Tech
Python · scikit-learn · Pandas · NumPy · Matplotlib · Seaborn · Jupyter

## Future work
- Try other models (Linear SVM, Naive Bayes, transformers)
- Tune TF-IDF and regularization settings
- Handle class imbalance across the 13 emotions
- Connect the model to a web front end
