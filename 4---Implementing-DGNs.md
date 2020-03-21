Let's have a look at one example to understand how the implementation of a DGN works. All DGNs must implement an ``init`` and ``forward`` methods with a predetermined signature (see below).

### Important remark

We expect the output of any DGN/Predictor/DGN+Predictor to be a tuple of the form
``(output of the model, embedding information,...,optional field)``. Keep this in mind, otherwise things will not work.

```python
class ToyDGN(nn.Module):
    """
    Simple Deep Graph Network that can be used to test the library
    """
    def __init__(self, dim_features, dim_target, predictor_class, config):
        """
        Initializes the model.
        :param dim_features: arbitrary object holding node/edge feature information
        :param dim_target: arbitrary object holding target information
        :param predictor_class: the class of the predictor that will classify node/graph embeddings produced by this DGN
        :param config: the configuration dictionary to extract further hyper-parameters
        """
        super().__init__()

        num_layers = config['num_layers']
        dim_embedding = config['dim_embedding']
        self.aggregation = config['aggregation']  # can be mean or max

        if self.aggregation == 'max':
            self.fc_max = nn.Linear(dim_embedding, dim_embedding)

        self.predictor = predictor_class(dim_features=dim_embedding*num_layers, dim_target=dim_target, config=config)

        self.layers = nn.ModuleList([])
        for i in range(num_layers):
            dim_input = dim_features if i == 0 else dim_embedding

            conv = SAGEConv(dim_input, dim_embedding)
            # Overwrite aggregation method (default is set to mean
            conv.aggr = self.aggregation

            self.layers.append(conv)

    def forward(self, data):
        """
        Forward pass
        :param data: A PyTorch Geometric Data object, possibly with some additional fields
        :return: a prediction
        """
        x, edge_index, batch = data.x, data.edge_index, data.batch

        x_all = []

        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index)
            if self.aggregation == 'max':
                x = torch.relu(self.fc_max(x))
            x_all.append(x)

        x = torch.cat(x_all, dim=1)
        data.x = x

        return self.predictor(data)
```

As you can see, the predictor is used as a black box, which guarantees an added level of modularity when experimenting with graph representation learning methods, let alone save lines of code.

Now, consider a standard machine learning model working on node/graph embeddings (the so-called Predictor):

```python
class LinearGraphPredictor(GraphPredictor):

    def __init__(self, dim_features, dim_target, config):
        super().__init__(dim_features, dim_target, config)
        self.W = nn.Linear(dim_features, dim_target, bias=True)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = global_add_pool(x, batch)
        return self.W(x), x
```
This is a linear model that first aggregates all node embeddings that were returned by the ToyDGN model and then applies a linear transformation.