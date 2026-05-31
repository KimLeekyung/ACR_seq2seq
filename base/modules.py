import pytorch_lightning as pl
from typing import Dict, Any, Optional
from base.utils import get_optimizer, get_scheduler


class BaseModule(pl.LightningModule):
    def __init__(
        self,
        model_config: Dict[str, Any],
        opt_config: Optional[Dict[str, Any]] = None,
        lr_config: Optional[Dict[str, Any]] = None,
        criterion_config: Optional[Dict[str, Any]] = None,
        metric_config: Optional[Dict[str, Any]] = None,
        **kwargs
    ):
        super().__init__()

        for name, value in kwargs.items():
            self.__setattr__(name, value)

        self.training_step_outputs = []
        self.validation_step_outputs = []
        self.test_step_outputs = []

        self.model_config = model_config
        self.opt_config = opt_config
        self.lr_config = lr_config
        self.criterion_config = criterion_config
        self.metric_config = metric_config

        self.model = self.configure_model()
        self.metrics = self.configure_metrics()

    def configure_model(self):
        raise NotImplementedError()

    def configure_metrics(self):
        raise NotImplementedError()

    def configure_optimizers(self):
        optim_name = self.opt_config.pop("optimizer_name")
        lr = self.opt_config.pop("lr")
        optimizer = get_optimizer(self.parameters(), lr, self.opt_config, name=optim_name)

        scheduler_name = self.lr_config.pop("scheduler_name")
        if scheduler_name is None:
            return optimizer
        else:
            scheduler = get_scheduler(optimizer, self.lr_config, name=scheduler_name)
            
            if scheduler_name in ["cycliclr"]:
                opt_dict = {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss", "interval": "step"}, "monitor": "val_loss"}
            else:
                opt_dict = {"optimizer": optimizer, "lr_scheduler": scheduler, "monitor": "val_loss"}
            return opt_dict
