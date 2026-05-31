import torch
from torch.utils.data import DataLoader
from typing import Dict, Any

from base.datamodules import BaseDataModule
from full_train.dataset import MusicDataset


class MusicDataModule(BaseDataModule):
    def __init__(self, config: Dict[str, Any], **kwargs):
        super().__init__(config, dataset=MusicDataset, **kwargs)
    
    def train_dataloader(self) -> torch.utils.data.DataLoader:
        return DataLoader(
            dataset=self.train_dataset, collate_fn=self.train_dataset.collate_fn, **self.dataloader_config
        )