class AugmentationPipeline:
    """Compose multiple augmentations into a pipeline."""
    def __init__(self, augmentations):
        """
        Args:
            augmentations: List of augmentation instances (in order of application).
        """
        self.augmentations = augmentations

    def __call__(self, signal):
        for augmentation in self.augmentations:
            signal = augmentation(signal)
        return signal