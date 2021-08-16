# Experiments

The experiment package has been designed to help you quickly start working on the most common training scenarios.

## Supervised Learning
![](https://github.com/diningphil/PyDGN/blob/master/images/supervised-learning.png)
In the supervised learning scenario, a DGN+Predictor is trained in an end-to-end fashion to classify the nodes/graph. A supervised loss function guides the learning process. For this kind of experiment, we expect that the configuration file contains:
```yaml
...
experiment: pydgn.experiment.supervised_task.SupervisedTask
grid:
    supervised_config:
        ...
```

## Semi-supervised Learning
![](https://github.com/diningphil/PyDGN/blob/master/images/semisupervised-learning.png)

In the semi-supervised learning scenario, a DGN is trained using an unsupervised loss to build nodes/graph embeddings. Then, a supervised loss function guides the learning process of a standard machine learning Predictor to solve the classification task. For this kind of experiment, we expect that the configuration file contains:
```yaml
...
experiment: pydgn.experiment.semi_supervised_task.SemiSupervisedTask
grid:
    unsupervised_config:
        ...
    supervised_config:
        ...
```

## Incremental Learning
![](https://github.com/diningphil/PyDGN/blob/master/images/incremental-learning.png)

In the incremental learning scenario, a DGN is trained one layer at a time in a [supervised](https://ieeexplore.ieee.org/abstract/document/4773279/)/[unsupervised](http://proceedings.mlr.press/v80/bacciu18a.html) way. After each layer is trained, an arbitrary function is executed to compute any kind of intermediate result as well as stop the incremental construction process. For this kind of experiment, we expect that the configuration file contains:
```yaml
...
experiment: pydgn.experiment.cgmm_incremental_task.CGMMTask
grid:
    layer_config:
        ...
        arbitrary_function_config:
            ...
```

