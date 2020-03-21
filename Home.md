![](https://github.com/diningphil/PyDGN/blob/master/images/pydgn-logo.png)

# About PyDGN

This is a Python library to easily experiment with [Deep Graph Networks](https://arxiv.org/abs/1912.12693) (DGNs). 

It helps you:
* Perform data preprocessing and splitting according to **hold-out** or **k-fold** strategies.
* Automatically run your experiments **in parallel** (CPU) without re-writing the same **model selection** & **risk assessment** code every time. The library supports sequential execution on a single GPU.
* Define the kind of experiment you would like to run. We already implemented experiments to perform **supervised**, **semi-supervised** and **incremental** learning. **Unsupervised** learning is straightforward: it can be seen as a supervised learning experiment where the final score is not computed based on target labels. 
* Define your favorite **DGN** to produce node embeddings, and combine it with a standard machine learning **Predictor** to solve classification and regression tasks.

This repository is built upon the [Pytorch Geometric Library](https://pytorch-geometric.readthedocs.io/en/latest/), which provides support for data management.

**This research software is provided as-is**. If you happen to use or modify this code, please remember to cite our tutorial paper:

[Davide Bacciu, Federico Errica, Alessio Micheli, Marco Podda: *A Gentle Introduction to Deep Learning for Graphs*](https://arxiv.org/abs/1912.12693). *Under Review*

If you are interested in a rigorous evaluation of Deep Graph Networks, check this out:

[Federico Errica, Marco Podda, Davide Bacciu, Alessio Micheli: *A Fair Comparison of Graph Neural Networks for Graph Classification*](https://openreview.net/pdf?id=HygDF6NFPB). *Proceedings of the 8th International Conference on Learning Representations (ICLR 2020).*
