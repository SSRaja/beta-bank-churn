# Beta Bank: predicting which customers will leave

A machine learning classification project for Beta Bank, which loses some customers every month. The model predicts from a customer's data whether they are likely to leave soon, so the bank can reach out in time.

## The question

Can a model predict which customers will leave with an F1 score of at least 0.59 on the test set, and how does its AUC-ROC compare with the F1?

## Data

The data comes from the TripleTen Data Scientist course and isn't included in this repository. The notebook reads it from `/datasets/Churn.csv`, the path used on the course platform: 10,000 customers with credit score, country, gender, age, tenure, balance, number of products, credit card, activity, estimated salary, and whether they left (20.4% did).

## Approach

- Dropped the three identifier columns and checked for duplicates again, looked at the distribution of every numeric feature with histograms and box plots, filled the 909 missing tenure values with the training median, one-hot encoded country and gender, and standardized the numeric features with a scaler fitted on the training set.
- Split the data 60/20/20, stratified by the target.
- Trained logistic regression, a decision tree and a random forest without fixing the class imbalance, then with three fixes applied to the training set only: class weights, upsampling and downsampling.
- Picked the final model and its classification threshold on the validation set by a rule stated in advance (highest validation F1), then tested it once on the test set and plotted its ROC curve.

## Key results

- Without fixing the imbalance no model reached an F1 of 0.59 on the validation set.
- The fixes raised F1 for logistic regression and the forest, while the tree barely changed. The best model is a random forest (`max_depth=10`, 60 trees) trained with class weights, at the default threshold of 0.5.
- **Test set: F1 0.630** (target 0.59) and **AUC-ROC 0.862**. Accuracy is 0.848, only 5.2 points above a model that always predicts "stayed", which is why accuracy isn't the measure for this task.
- AUC-ROC stayed about 0.86 to 0.87 for every forest, with or without a fix, while F1 changed much more: the model ranks customers by risk well, and F1 shows how good the yes/no list is at one cut-off.

## Charts

The `charts/` folder holds the notebook's thirteen charts: a histogram and a box plot of each numeric feature (credit score, age, tenure, balance, number of products and estimated salary) and the ROC curve of the final model on the test set.

## Tools

Python, pandas, NumPy, scikit-learn, Matplotlib, Jupyter Notebook

## Files

```
README.md
beta-bank-churn.ipynb   the notebook, with its outputs
charts/                 the charts from the notebook as PNG files
```
