![](https://github.com/diningphil/PyDGN/blob/master/images/evaluation-framework.png)

The evaluation framework is divided into two logically distinct procedures, namely, model selection and risk assessment.

### Risk Assessment
This is the process that allows you to estimate the real generalization performance of your model on a **test** set. It should **not be confused** with *model selection*

### Model Selection
This process selects the best hyper-parameters configuration on a given **validation** set that is **disjoint from the test set** used for risk assessment.

In recent years, this crucial distinction has become more and more blurred in the graph representation learning field. In [our paper](https://openreview.net/pdf?id=HygDF6NFPB), we provide a critical analysis of this recent trend.

### Hold-out split
This technique splits the dataset into two parts. If hold-out is used for **risk assessment**, then the dataset will be divided into *outer* **training** and **test** (disjoint) sets. The *outer* training set will be further split by the model selection procedure. 

On the other hand, if hold-out is used for **model selection**, then the *outer* **training** set will be split into *inner* **training** and **validation** (disjoint) sets.

### K-fold split
This technique splits the dataset into K parts. If k-fold is used for **risk assessment**, then there will be K distinct *outer* **training** and **test** (disjoint) sets. Each of the K *outer* training sets will be further split by the associated model selection procedure. Therefore, there will be K model selection procedures in total, and outer test results will be averaged to return an estimate of the model performances.

On the other hand, if k-fold is used for **model selection**, then the *outer* **training** set will be split into K distinct *inner* **training** and **validation** (disjoint) sets. The selected hyper-parameters configuration is the one that works best (on average) on all K validation sets.

## For a visual example of an outer 10-fold risk assessment procedure and an inner hold-out model selection procedure, you can check the [appendix of our paper](https://openreview.net/pdf?id=HygDF6NFPB).