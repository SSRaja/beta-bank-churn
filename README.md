# Beta Bank: predicting which customers will leave

A classification model that flags bank customers who are likely to leave. It is the Sprint 8 project (Supervised Learning) of TripleTen's Data Scientist program: the brief and the data come from the course, and the bank is the course's scenario. The task was an F1 score of at least 0.59 on a held-out test set, compared with AUC-ROC.

**Notebook:** [beta-bank-churn.ipynb](beta-bank-churn.ipynb)

## Results

- **Test set: F1 0.630 and AUC-ROC 0.862**, from a random forest (`max_depth=10`, 60 trees) trained with class weights.
- Of the 407 customers in the test set who left, the model finds 259 (recall 0.636). Of the 415 customers it flags, 259 left (precision 0.624).
- 20.4% of customers left, so a model that always answers "stayed" is right 79.6% of the time. The final model's accuracy is 0.848, only 5.2 points better, which is why accuracy isn't the measure here.
- Without handling the class imbalance, no model reached 0.59 on the validation set. Class weights, upsampling and downsampling all lifted the forest and the logistic regression. For the forest, moving the classification threshold did nearly as much as rebalancing.
- Five-fold cross-validation on the 8,000 rows outside the test set gave a mean F1 of 0.608, below the single test result of 0.630.

![Precision and recall of the final model on the test set, with the chosen threshold marked](charts/14-precision-recall-curve-test-set.png)

The curve is the trade the bank would make: finding more of the customers who leave means flagging more who would have stayed. Where to sit on it depends on what a retention offer costs compared with a lost customer, and the data doesn't say.

![Feature importances of the final random forest](charts/15-feature-importances.png)

Age and the number of products carry about half of the forest's importance. That shows what the model splits on, not why customers leave.

## Approach

- Split 60/20/20 into training, validation and test sets, stratified by the target.
- Everything learned from the data is learned from the training set only: the median that fills the 909 missing `Tenure` values, and the scaler.
- Logistic regression, a decision tree and a random forest are compared without any fix for the imbalance, then with three fixes applied to the training set only: class weights, upsampling and downsampling.
- The final model is picked by a rule written down before the results (highest validation F1). Its threshold is then tuned on the validation set, and it is tested once.

## What was added after the course project

Sections 1 to 4 and the conclusion are the project as submitted. Section 5 was added later. It doesn't change the model and doesn't use the test set to choose anything:

- precision, recall and the confusion matrix on the test set;
- feature importances;
- a check that encoding the text columns before the split leaked nothing (an encoder fitted on the training rows alone gives identical columns);
- five-fold cross-validation of the final settings;
- the model comparison again with every candidate at its own best threshold (the same model wins).

The charts use one common style, set in a cell after the imports. The numbers they show are unchanged.

## Limits

- The validation F1 of 0.644 is the best of 664 settings tried on the same 2,000 rows, so part of it is luck. The test F1 (0.630) and the cross-validated mean (0.608) are the fairer figures, and both are close to the 0.59 target.
- One dataset of 10,000 customers at one moment. Nothing here shows how the model would do on later customers.
- The model predicts who leaves, not what would make them stay.

## Data

`Churn.csv`: 10,000 rows, one per customer, with credit score, country, gender, age, tenure, balance, number of products, credit card, activity, estimated salary and the target `Exited`. The file comes from the TripleTen course and isn't included in this repository.

## Run it

The notebook looks for the data in `/datasets` (the course platform), then in a `data/` folder next to the notebook. Setting the `DATA_DIR` environment variable overrides both.

```
python3.9 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt jupyter
jupyter notebook beta-bank-churn.ipynb
```

`requirements.txt` pins the versions the notebook was last run with, on Python 3.9.

With these versions a full run reproduces every figure above. The top forests are nearly tied on the validation set, so other scikit-learn versions can pick a different one: an earlier run on a newer version chose the upsampled forest and scored a test F1 of 0.626.

## Tools

Python, pandas, NumPy, scikit-learn, Matplotlib, Jupyter
