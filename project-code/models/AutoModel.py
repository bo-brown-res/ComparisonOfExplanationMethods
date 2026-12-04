from abc import ABC, abstractmethod


class AutoModel(ABC):
    """
    The AutoModel base class. Classes that implement this abstract base class and which are located in the models folder
    should be automatically available (no code changes are required). Using the model is as simple as setting the
    'model_class' field in the configuration file to be the name of the class you have defined.
    """

    @abstractmethod
    def forward(self, batch):
        pass


    @abstractmethod
    def predict(self, batch):
        """
        Makes a prediction. For classification tasks, this is expected to be the class label, not the logits. Does not
            replace the forward() call on torch modules.
        Arguments:
            batch: Any object containing the input data 'x' used to make the prediction.
        Returns:
            prediction: The prediction for your labels.
        """
        pass


    def pre_iter(self, **kwargs):
        """
        A step for any (optional) additional processing before a single forward-backward pass over the model (the
            processing of a single batch)
        Arguments:
            **kwargs: The optional arguments
        Returns:
            None
        """
        pass

    def post_iter(self, **kwargs):
        """
        A step for any (optional) additional processing at the end of a single forward-backward pass over the model (the
            processing of a single batch)
        Arguments:
            **kwargs: The optional arguments
        Returns:
            None
        """
        pass

    def post_epoch(self, **kwargs):
        """
        A step for any (optional) additional processing at the end of an epoch
        Arguments:
            **kwargs: The optional arguments
        Returns:
            None
        """
        pass