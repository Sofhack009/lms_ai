def requires_label_encoder(method):
    """
    Decorator to ensure that self.label_encoder is initialized before method call.
    Raises RuntimeError if not set.
    """
    def wrapper(self, *args, **kwargs):
        if self.label_encoder is None:
            raise RuntimeError(f"Label encoder must be initialized before calling {method.__name__}")
        return method(self, *args, **kwargs)
    return wrapper
