![](https://github.com/diningphil/PyDGN/blob/master/images/high-level.png)

Using PyDGN is very simple, and it only requires an initial data preparation step before configuring and launching the experiment.

## Step 1: Data preparation

To prepare the data necessary for the experiments, we rely on a YAML configuration file like this one:
```yaml
splitter:
  root: SPLITS/
  class_name: pydgn.datasets.splitter.Splitter
  args:
    n_outer_folds: 10
    n_inner_folds: 1
    seed: 42
    stratify: True
    shuffle: True
    val_ratio: 0.1
    test_ratio: 0.1
dataset:
  root: DATA/
  class_name:  pydgn.datasets.datasets.TUDataset
  args:
    root: DATA/
    name: NCI1
  # useful for social datasets with no node features
  transforms:
      - class_name:  pydgn.datasets.transforms.ConstantIfEmpty
        args:
          value: 1
```
In particular:
* root &#8594; the folder in which the splits or dataset will be stored
* name &#8594; the name of the dataset
* class_name &#8594; the class that is responsible for the creation of the splits or dataset
* splitter &#8594; the class that is responsible for the splitting of the dataset
* n_inner_folds &#8594; the folds to use for model selection (find the best hyper-parameters). 1 means Hold-out, and >1 means K-fold
* n_outer_folds &#8594; the folds to use for risk assessment (estimate the model true generalization capabilities). 1 means Hold-out, and >1 means K-fold
* seed &#8594; the seed used (it is machine-dependent)
* val_ratio &#8594; percentage of the training data to extract as a validation set when generating the data splits. This will extract a validation set for both model selection and risk assessment phases, in case one wants to use early stopping (as it usually happens).
* test_ratio &#8594; percentage of the training data to extract as a test set when generating the data splits
* other_args &#8594; dictionary that will be passed as part of the kwargs to the dataset class of *class_name*
* pre_filter &#8594; preprocess the data before storing on disk (same semantic as Pytorch Geometric)
* transform &#8594; preprocess the data every time a sample is requested (same semantic as Pytorch Geometric)


Note that this will also create a ``SPLITS`` folder in which the splits indices will be saved. This folder is created in the PyDGN repository path to allow for the easy commit of the splits.

At this point, it is sufficient to run ``python PrepareDataset.py --config-file [your-config-file.yml]`` to create the dataset and the splits.

### Important Remark 
If you change some options in the dataset configuration file, e.g. ``other_args``, you have to delete the dataset folder before running the command, otherwise the dataset will not be processed again. The same goes for the data splits.

## Step 2: Experiment configuration
Similarly, we need a YAML configuration for the experiment, where we specify some meta-level information as well as all the configurations that should be tried during model selection:

```yaml
model: pydgn.model.dgn.toy_dgn.ToyDGN
experiment: pydgn.experiment.supervised_task.SupervisedTask
higher_results_are_better: True
log_every: 1
dataset_getter: pydgn.data.provider.DataProvider
device: cuda
num_dataloader_workers: 3  # > 0 only with --debug option and GPU device
pin_memory: True  # True only with --debug option and GPU device
seed: 42
grid:
  supervised_config:
    checkpoint: True
    batch_size:
      - 32
      - 64
    epochs:
      - 3
    dim_embedding:
      - 4
    num_layers:
      - 5
    aggregation:
      - mean
    optimizer:
      - class_name: pydgn.training.callback.optimizer.Optimizer
        args:
          optimizer_class_name: torch.optim.Adam
          lr: 0.01
          weight_decay: 0.

    scheduler:
      - null
    loss:
      - pydgn.training.callback.loss.MulticlassClassificationLoss
    scorer:
      #- pydgn.training.callback.score.MulticlassAccuracyScore
      - class_name: pydgn.training.callback.score.MultiScore
        args:
          # used at model selection time. Should be the one on which to perform early stopping
          main_scorer: pydgn.training.callback.score.MulticlassAccuracyScore
          my_metric2: pydgn.training.callback.score.Toy1Score
    predictor:
      - pydgn.model.predictor.graph_predictor.LinearGraphPredictor
    wrapper:
      - pydgn.training.engine.TrainingEngine
    l2:
      - 0.
    gradient_clipping:
      - null
    dropout:
      - 0.
    early_stopper:
      - class_name:
          - pydgn.training.callback.early_stopping.PatienceEarlyStopper
        args:
          patience:
            - 5
          # Should be the name of the main_scorer in MultiScore
          monitor: validation_Multiclass Accuracy # (train_,validation_)[name_of_the_scorer_or_loss_to_monitor]
          mode: max
          checkpoint: True
    plotter:
      - pydgn.training.callback.plotter.Plotter
    shuffle:
      - True
```
In particular, the keys that are necessary for the library to work are:

* model &#8594; the DGN to be trained
* experiment &#8594; specify the kind of experiment: supervised/semi-supervised/incremental (see LaunchExperiments.py)
* higher_results_are_better &#8594; whether the model selection should select the configuration with the highest or lowest scores
* dataset-getter &#8594; the class that will be responsible for providing the correct subset of the data according to the pre-generated splits.
* device &#8594; the device on which to run. For multiprocessing, use cpu.
* grid &#8594; below this field we specify the configurations to try at model selection time in the form of a grid search
* supervised_config &#8594; this is the name of the field holding the supervised learning configurations. For semi-supervised learning, there will be two of these fields, namely *unsupervised_config* and *supervised_config*. Instead, incremental architectures need a *layer_config* key. You can have a look at the configuration sample files to get an idea.
* batch_size &#8594; mini-batch size
* epochs &#8594; training epochs
* optimizer &#8594; the optimizer, which must be one of (or subclass) those defined in ``training.core.callback.optimizer``.
* loss &#8594; the loss, which must be one of (or subclass) those defined in ``training.core.callback.loss``.
* scorer &#8594; the scorer, which must be one of (or subclass) those defined in ``training.core.callback.score``.
* predictor &#8594; if you want to clearly separate a DGN from the part of the network that classifies a node/graph embedding, you can rely on this predictor field. The class will be passed on to the DGN when initializing it.
* early_stopper &#8594; the early stopper, which must be one of (or subclass) those defined in ``training.core.callback.early_stopping``.
* wrapper &#8594; the class responsible for training. See training.core.engine or the [wiki](https://github.com/diningphil/PyDGN/wiki/5--Training-engine) for more info.

## Step 3: Launch the experiment!

All is left is to launch the experiment. Assume we created the splits for a 10-fold risk assessment procedure with an inner hold-out model selection procedure. Then, you can launch your experiments in parallel by simply typing

```bash
python Launch_Experiments.py --config-file [your_exp_config_file.yml] --data-splits SPLITS/NCI1/NCI1_outer10_inner1.splits --data-root DATA --dataset-class datasets.datasets.TUDatasetInterface --dataset-name NCI1 --outer-processes 10 --inner-processes 3 --final-training-runs 1 --result-folder RESULTS_DEBUG --debug
```
When everything works, remove the ``--debug`` option. This will create 30 processes that will run in parallel the 10 different model selections, i.e, 3 processes for each outer fold.

Note that ``device: cuda:[n]`` is supported only in sequential execution. Multiprocessing on GPU is not supported yet, but we are planning to extend the library in this direction.
