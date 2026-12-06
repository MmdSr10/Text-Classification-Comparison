# Text Classification Comparison

A machine learning project for detecting toxic and attacking comments using classical machine learning algorithms and deep learning.

The project compares four classification algorithms on the **WikiAttack dataset**:

- Logistic Regression
- Multinomial Naive Bayes
- Linear Support Vector Machine (SVM)
- Long Short-Term Memory (LSTM)

The main objective is to compare their classification performance using multiple evaluation metrics.

## Project Structure

```text
Text-Classification-Comparison/
│
├── data/
│   └── raw/
│
├── models/
│
├── results/
│   ├── model_comparison.csv
│   └── plots/
│       ├── f1_comparison.png
│       ├── precision_recall_comparison.png
│       └── auc_comparison.png
│
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── evaluation/
│   └── experiments/
│
└── README.md
```

## Dataset

This project uses the **WikiAttack dataset**, which contains Wikipedia comments annotated for personal attacks.

The dataset consists of two files:

- `attack_annotated_comments.tsv`
- `attack_annotations.tsv`

### Dataset Sources

- [Annotated Comments](https://ndownloader.figshare.com/files/7554634)
- [Attack Annotations](https://ndownloader.figshare.com/files/7554637)

### Data Splits

| Split | Number of Samples |
|---|---:|
| Train | 69,526 |
| Dev | 23,160 |
| Test | 23,178 |
| **Total** | **115,864** |

### Label Generation

The annotation data is aggregated to obtain an attack score for each comment.

The binary classification label is generated using the following rule:

- Mean attack score greater than 0.5 → Class 1
- Mean attack score less than or equal to 0.5 → Class 0

Class 1 represents attacking comments, while Class 0 represents non-attacking comments.

**Note:** This is the label-generation procedure implemented in this project.

## Data Preprocessing and Feature Extraction

Different feature extraction approaches are used depending on the algorithm.

### TF-IDF

TF-IDF is used for the classical machine learning algorithms.

Configuration:

- Maximum features: 20,000
- N-gram range: (1, 1)
- Vocabulary is fitted using training data only.
- Development and test data are transformed using the fitted vectorizer.

The resulting feature matrices are stored as sparse matrices.

### Text Tokenization

For the LSTM model, TensorFlow's `TextVectorization` layer is used.

Configuration:

- Maximum vocabulary size: 20,000
- Maximum sequence length: 150
- Output mode: Integer sequences
- Vocabulary fitted using training data only.

## Machine Learning Models

### 1. Logistic Regression

A linear classification algorithm used as a baseline.

Configuration:

- C = 1
- Class weight = balanced
- Solver = liblinear
- Maximum iterations = 1000

### 2. Multinomial Naive Bayes

A probabilistic classifier commonly used for text classification.

Configuration:

- Alpha = 1.0
- Fit prior = True

### 3. Linear SVM

A linear Support Vector Machine classifier.

Configuration:

- C = 1.0
- Class weight = balanced
- Maximum iterations = 2000

### 4. LSTM

A recurrent neural network designed to process sequential text data.

Architecture:

1. Embedding layer (128 dimensions)
2. LSTM layer (64 units)
3. Dropout (0.3)
4. Dense layer (32 units, ReLU)
5. Dropout (0.2)
6. Output layer (1 unit, Sigmoid)

Additional configuration:

- Optimizer: Adam
- Learning rate: 0.001
- Loss function: Binary Cross-Entropy
- Batch size: 64
- Maximum epochs: 5
- Early Stopping based on validation loss
- Class weighting to address class imbalance

## Evaluation Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision (AP)

The development set is used for model selection and threshold selection for the classical models.

The test set is reserved for final evaluation.

## Experimental Results

The following table presents the final test results.

| Metric | Logistic Regression | Naive Bayes | Linear SVM | LSTM |
|---|---:|---:|---:|---:|
| Accuracy | **0.9443** | 0.9311 | 0.9425 | 0.9251 |
| Precision | 0.8019 | 0.7516 | **0.8025** | 0.6440 |
| Recall | 0.7065 | 0.6281 | 0.6854 | **0.8276** |
| F1-score | **0.7512** | 0.6843 | 0.7393 | 0.7244 |
| ROC-AUC | **0.9596** | 0.9164 | 0.9494 | 0.9458 |
| Average Precision | **0.8394** | 0.7580 | 0.8241 | 0.8191 |

### Decision Thresholds

| Model | Test Threshold |
|---|---:|
| Logistic Regression | 0.71 |
| Naive Bayes | 0.20 |
| Linear SVM | 0.40 |
| LSTM | 0.50 |

Thresholds for the classical models were selected using the development set. LSTM was evaluated using the default threshold of 0.5.

Therefore, the comparison should be interpreted with this difference in threshold selection in mind.

## Result Visualizations

### F1-score Comparison

![F1-score Comparison](results/plots/f1_comparison.png)

### Precision and Recall Comparison

![Precision and Recall Comparison](results/plots/precision_recall_comparison.png)

### ROC-AUC and Average Precision Comparison

![ROC-AUC and PR-AUC Comparison](results/plots/auc_comparison.png)

## Conclusion

The experiments show that Logistic Regression achieved the highest F1-score, ROC-AUC, and Average Precision among the evaluated models.

Linear SVM achieved the highest Precision, while LSTM achieved the highest Recall.

These results demonstrate that classical machine learning models can remain highly competitive for text classification tasks, while LSTM provides a different balance between Precision and Recall.

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- TensorFlow / Keras
- Matplotlib
- SciPy

## Future Improvements

- Experiment with additional text datasets.
- Evaluate more deep learning architectures.
- Improve model reproducibility using fixed random seeds.
- Compare models under a common decision threshold.
- Explore additional text preprocessing techniques.

## Author

**Mohammad**

GitHub: [MmdSr10](https://github.com/MmdSr10)