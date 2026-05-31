import os
import math
import torch
import getpass
import socket
import numpy as np
from tqdm import tqdm
from glob import glob
from collections import OrderedDict, defaultdict 
import pytorch_lightning as pl

from base.utils import eval_, check_processed, logger, reserve_data
from base.run import BaseRun
from full_train.utils import ChordMetrics
from pre_train.modules import TEModule
from pre_train.datamodules import TEDataModule
from pre_train.dataset import LARGE_VOCAB_CLASS


class TERun(BaseRun):
    def __init__(self, **kwargs):
        self.module = TEModule
        super().__init__(**kwargs)
        
    def _task_specific_args(self):
        self.parser.add_argument("--fold", type=int, default=0)
        self.parser.add_argument(
            "--freeze", default=False, type=lambda x: (str(x).lower() == "true")
        )
        
    def _get_trainer(self):
        self.trainer = pl.Trainer(
            devices=self.kwargs["ngpus"] if self.device == "gpu" else 1,
            accelerator=self.device,
            num_nodes=self.args.num_nodes,
            precision="16-mixed" if self.args.precision == 16 else self.args.precision,
            logger=self.logger,
            callbacks=[self.checkpoint_callback, self.early_stop_callback],
            max_epochs=10000,
        )
        
    def _get_model(self):
        model_config = self.config.model[self.config.experiment["model_name"]][self.kwargs["label_type"]]
        opt_config = self.config.optimizer
        opt_config["optimizer_name"] = self.args.optim_name
        opt_config["lr"] = self.config.experiment["lr"]
        lr_config = self.config.scheduler
        lr_config["scheduler_name"] = self.args.sched_name
        metric_config = self.config.experiment
        data_dir = self.config.data_io["path"][self.username][self.hostname]["data"]
        self.model = self.module(
            model_config,
            opt_config,
            lr_config,
            metric_config,
            data_dir=data_dir,
            signal_processor=self.kwargs["signal_processor"],
            **self.config.data_io,
        )
        if self.kwargs["resume_from_checkpoint"]:
            self.model.model = self.module.load_from_checkpoint(
                self.kwargs["resume_from_checkpoint"], map_location=self.kwargs["device"]
            ).model.to(self.kwargs["device"])
            logger.info(f"resume from {self.kwargs['resume_from_checkpoint']}")
        else:
            pt_path = os.path.join("/ckpt_path/", f"best_model_fold{self.args.fold}.ckpt")
            ckpt = torch.load(pt_path, map_location=self.kwargs["device"])
            ckpt_final = ckpt.copy()
            for k, v in ckpt.items():
                ckpt_final.pop(k)
                ckpt_final[k.replace('model.', '')] = v
            
            self.model.model.encoder.load_state_dict(ckpt_final)
            if self.args.freeze:
                for param in self.model.model.encoder.parameters():
                    param.requires_grad = False

    def _get_data_loader(self, hvd=None):
        self.data_module = TEDataModule(
            self.config,
            username=self.username,
            hostname=self.hostname,
            audio_processor=self.kwargs["audio_processor"],
            seed=self.args.seed,
            fold=self.args.fold,
            hvd=hvd)
            
    def _load_restored_model(self):
        best_ckpt_path = os.path.join(self.kwargs["asset_path"], "model", "best_model.ckpt")
        if os.path.exists(best_ckpt_path):
            ckpt = torch.load(best_ckpt_path, map_location=self.kwargs["device"])
            new_ckpt = OrderedDict()
            for k, v in ckpt.items():
                if k.startswith("model."):
                    new_ckpt[k[6:]] = v
                elif k.startswith("signal"):
                    pass
                else:
                    new_ckpt[k] = v
            self.model.model.load_state_dict(new_ckpt)
            self.model.eval().to(self.kwargs["device"])
        else:
            best_ckpt_path = os.path.join(self.kwargs["asset_path"], "model", "best.ckpt")
            if not os.path.exists(best_ckpt_path):
                last_ckpt_paths = glob(os.path.join(self.kwargs["asset_path"], "model", "last*.ckpt"))
                if len(last_ckpt_paths) == 1:
                    last_ckpt_path = last_ckpt_paths[0]
                else:
                    last_ckpt_idx = np.argmax(
                        [
                            int(
                                os.path.basename(i)
                                .replace("last.ckpt", "last-v0.ckpt")
                                .replace("last-v", "")
                                .replace(".ckpt", "")
                            )
                            for i in last_ckpt_paths
                        ]
                    )
                    last_ckpt_path = last_ckpt_paths[last_ckpt_idx]
                last_ckpt = torch.load(last_ckpt_path, map_location=self.kwargs["device"])
                for k, v in last_ckpt["callbacks"].items():
                    if "ModelCheckPoint" in k:
                        best_ckpt_path = v["best_model_path"]
            self.model.model = (
                self.module.load_from_checkpoint(best_ckpt_path, map_location=self.kwargs["device"])
                .model.eval()
                .to(self.kwargs["device"])
            )
        logger.info(f"load model from {best_ckpt_path}")
        
    def _test_with_audio(self):
        if hasattr(self.data_module, "train_dataset"):
            dataset = self.data_module.train_dataset
        elif hasattr(self.data_module, "val_dataset"):
            dataset = self.data_module.val_dataset
        elif hasattr(self.data_module, "test_dataset"):
            dataset = self.data_module.test_dataset
        else:
            dataset = self.data_module.get_dataset(mode="test")

        for dataset_name in dataset.dataset_list:
            if dataset_name in dataset.only_training:
                continue

            test_list_path = os.path.join(dataset.data_split_dir % self.args.fold, dataset_name, "eval.txt")
            
            with open(test_list_path, "r") as f:
                test_list = [n.replace("\n", "") for n in f.readlines()]

            audio_dir = os.path.join(dataset.data_dir, "audio", dataset_name)
            label_dir = os.path.join(dataset.data_dir, "label", dataset_name)
            audio_paths = []
            for title in test_list:
                audio_path = os.path.join(audio_dir, title + ".mp3")
                if os.path.exists(audio_path):
                    audio_paths.append(audio_path)

            save_dir = os.path.join(self.kwargs["asset_path"], "results", dataset_name)
            if len(audio_paths) > 0:
                # batch processing
                self._batch_processing(audio_paths=audio_paths, save_dir=save_dir)

                # compute metric
                results = defaultdict(list)
                chord_metrics = ChordMetrics()
                for i in test_list:
                    ref_path = os.path.join(label_dir, i + ".lab")
                    est_path = os.path.join(save_dir, i + ".lab")
                    if all([os.path.exists(i) for i in [ref_path, est_path]]):
                        chord_metrics.compute_scores(ref_path, est_path)
                chord_metrics.compute_average_score()
                for k, v in chord_metrics.average_score.items():
                    results[k] = v

                print(dataset_name)
                num_songs = len(audio_paths)
                for k, v in results.items():
                    print(f"{k}_{num_songs}: {v}")

    def _batch_processing(self, audio_paths=None, save_dir=None):
        preprocess_info = self.config.data_io["preprocess"][self.kwargs["label_type"]]
        sr = eval_(preprocess_info["sr"])
        hop_length = eval_(preprocess_info["hop_length"])
        crop_length = eval_(preprocess_info["crop_length"])
        fps = sr / hop_length
        unit_time = 1 / fps
        n_timestep = crop_length // hop_length

        if audio_paths is None:
            audio_paths = glob(os.path.join(self.args.audio_dir, "*.mp3")) + glob(
                os.path.join(self.args.audio_dir, "*.wav")
            )
        if save_dir is None:
            save_dir = self.args.save_dir
            
        if len(audio_paths) > 0:
            os.makedirs(save_dir, exist_ok=True)
        audio_paths = check_processed(audio_paths, self.args.save_dir)

        for audio_path in tqdm(audio_paths):
            save_path = os.path.join(                                                                                                                 
                save_dir, os.path.basename(audio_path).replace(".mp3", ".lab").replace(".wav", ".lab")
            )
            reserved, reserved_path = reserve_data(audio_path, save_dir)
            if os.path.exists(save_path) or reserved:
                continue

            label_list = dict()
            waveform, _ = self.kwargs["audio_processor"].load(audio_path, sr=sr)
            waveform = waveform.to(self.kwargs["device"])
            spectrogram = self.kwargs["signal_processor"](waveform)
            spectrogram = spectrogram.squeeze(0).permute(1, 0)
            label_list["spec_seq"] = spectrogram

            num_pad = n_timestep - (spectrogram.shape[0] % n_timestep)
            spectrogram = torch.cat((spectrogram, torch.zeros(num_pad, spectrogram.shape[1]).to(spectrogram.device)))
            num_instance = spectrogram.shape[0] // n_timestep

            start_time = 0.0
            lines = []
            with torch.no_grad():
                self.model.model.eval()
                spectrogram = spectrogram.unsqueeze(0)
                for t in range(num_instance):
                    results = self.model.model(spectrogram[:, n_timestep * t : n_timestep * (t + 1), :])
                    _, prediction = torch.max(results["logits"], dim=-1)
                    prediction = prediction.squeeze()
                    for i in range(n_timestep):
                        if t == 0 and i == 0:
                            prev_chord = prediction[i].item()
                            continue
                        if prediction[i].item() != prev_chord:
                            lines.append(
                                '%.3f %.3f %s\n' % (start_time, unit_time * (n_timestep * t + i), LARGE_VOCAB_CLASS[prev_chord]))
                            start_time = unit_time * (n_timestep * t + i)
                            prev_chord = prediction[i].item()
                        if t == num_instance - 1 and i + num_pad == n_timestep:
                            if start_time != unit_time * (n_timestep * t + i):
                                lines.append('%.3f %.3f %s\n' % (start_time, unit_time * (n_timestep * t + i), LARGE_VOCAB_CLASS[prev_chord]))
                            break

            # lab file write
            with open(save_path, 'w') as f:
                for line in lines:
                    f.write(line)
            try:
                os.remove(reserved_path)
            except:
                pass


if __name__ == "__main__":
    _run = TERun(hparams_dir=os.path.dirname(os.path.abspath(__file__)))
