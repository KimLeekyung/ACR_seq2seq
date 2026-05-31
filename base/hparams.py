import ruamel.yaml as yaml


class HParams(object):
    # Hyperparameter class using yaml
    def __init__(self, **kwargs):
        self.__dict__ = kwargs

    def add(self, *args, **kwargs):
        if len(args) > 0:
            with open(args[0], "r") as f:
                kwargs = yaml.safe_load(f)
        old_keys = list(self.__dict__.keys())
        kwargs = {k: v for k, v in kwargs.items() if k not in old_keys}
        self.__dict__.update(kwargs)

    def update(self, *args, **kwargs):
        if len(args) > 0:
            with open(args[0], "r") as f:
                kwargs = yaml.safe_load(f)
        self.__dict__.update(kwargs)
        return self

    def save(self, path):
        with open(path, "w") as f:
            yaml_ = yaml.YAML(typ='unsafe', pure=True)
            yaml_.dump(self.__dict__, f)
        return self

    def __repr__(self):
        return "\nHyperparameters:\n" + "\n".join([" {}={}".format(k, v) for k, v in self.__dict__.items()])

    @classmethod
    def load(cls, path):
        with open(path, "r") as f:
            y = yaml.YAML(typ="safe", pure=True)
            return cls(**y.load(f))