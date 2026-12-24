# Breast cancer classification with logistic regression

I built a logistic regression model from scratch in NumPy after finishing the first course in Andrew Ng’s Machine Learning Specialization. I started with loops for the loss and gradients, then checked that my vectorized functions gave the same results.

[Open the notebook](breast_cancer_classification.ipynb)

## Test results

The model correctly classified **111 of 114 samples (97.37%)**. Two of the three mistakes were malignant cases classified as benign.

| Actual diagnosis | Predicted malignant | Predicted benign | Recall |
|---|---:|---:|---:|
| Malignant | 40 | 2 | 95.24% |
| Benign | 1 | 71 | 98.61% |

There were only 42 malignant samples in the test set. A single missed case changes malignant recall by about 2.38 percentage points. This is a learning project, and these results do not establish clinical reliability.

## How I chose the model

I used scikit-learn to load the data and create stratified training, validation and test sets (341, 114 and 114 samples). I standardized all three using the training means and standard deviations.

Seven of the eight L2 penalty strengths I tried gave the same validation accuracy after 1,000 iterations. Comparing log loss helped me see differences in the predicted probabilities. The lowest validation loss was 0.055309 after 50,000 iterations with a learning rate of 0.01 and no L2 penalty.

In this dataset, class 1 means benign. Lowering the threshold from 0.50 to 0.40 corrected one benign prediction on the validation set without missing any additional malignant cases. I chose 0.40 before testing.

When I reviewed the full table later, I noticed that 0.31 corrected one more benign prediction. The notebook shows the three samples near the cutoff that explain the difference. The test results above are for the original 0.40 threshold.

## Run locally

With Python 3.12 installed, open a terminal in the repository folder and run the following commands. A virtual environment is recommended.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab breast_cancer_classification.ipynb
```

Run the cells in order. The dataset comes with scikit-learn, so there’s no separate download.

## Dataset

Wolberg et al. (1993). [Breast Cancer Wisconsin (Diagnostic)](https://doi.org/10.24432/C5DW2B). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
