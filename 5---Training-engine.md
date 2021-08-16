![](https://github.com/diningphil/PyDGN/blob/master/images/observer.png)

To handle various kinds of training loops in a flexible way, we implemented a training engine following the **Observer design pattern**. The training engine is an event dispatcher that triggers the following events at training/inference time:

```python
on_fetch_data

on_fit_start

on_fit_end
    
on_epoch_start
    
on_epoch_end

on_training_epoch_start

on_training_epoch_end
    
on_eval_epoch_start
    
on_eval_epoch_end
    
on_training_batch_start
    
on_training_batch_end

on_eval_batch_start
    
on_eval_batch_end

on_forward

on_backward

on_compute_metrics
```

When each event is triggered, a shared ``State`` object is passed to the **callback** object implementing these methods. Callbacks modify the information contained in State to serve any kind of purpose, from backpropagating the error in the network to generating plots for future use. 

The callbacks that are executed when an event is triggered are (in order):
1. Engine Callback
2. Loss function
3. Score function
4. Gradient Clipper (if not null in the config file)
5. Optimizer
6. Early stopper (if not null in the config file)
7. Scheduler (if not null in the config file)
8. Plotter (if not null in the config file)