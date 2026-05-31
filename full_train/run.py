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
from full_train.datamodules import MusicDataModule
from full_train.modules import MusicModule
from full_train.dataset import LABEL_DICT, LABEL_CLASS, TIME_CLASS, NOTE_CLASS, QUALITY_CLASS
from full_train.model import ChordTransformer
from full_train.utils import ChordMetrics

ROOT_START = len(TIME_CLASS)
ROOT_END = len(TIME_CLASS) + len(NOTE_CLASS) - 1
QUALITY_START = len(TIME_CLASS) + len(NOTE_CLASS)
QUALITY_END = len(TIME_CLASS) + len(NOTE_CLASS) + len(QUALITY_CLASS) - 1

class MusicRun(BaseRun):
    def __init__(self, **kwargs):
        self.module = MusicModule
        super().__init__(**kwargs)
        
    def _task_specific_args(self):
        self.parser.add_argument("--fold", type=int, default=None)
        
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

    def _get_data_loader(self, hvd=None):
        self.data_module = MusicDataModule(
            self.config,
            username=self.username,
            hostname=self.hostname,
            audio_processor=self.kwargs["audio_processor"],
            seed=self.args.seed,
            fold=self.args.fold,
            hvd=hvd)

    def _get_model(self):
        model_config = self.config.model[self.config.experiment["model_name"]][self.kwargs["label_type"]]
        opt_config = self.config.optimizer
        opt_config["optimizer_name"] = self.args.optim_name
        opt_config["lr"] = self.config.experiment["lr"]
        lr_config = self.config.scheduler
        lr_config["scheduler_name"] = self.args.sched_name
        metric_config = self.config.experiment
        data_dir = self.config.data_io["path"][self.username][self.hostname]["data"]
        self.model = MusicModule(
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
            logger.info(f"load model from {best_ckpt_path}")
        else:
            pt_path = "best_model_dir/best_model.ckpt"
            ckpt = torch.load(pt_path, map_location=self.kwargs["device"])
            ckpt_final = ckpt.copy()
            for k, v in ckpt.items():
                if 'dec' in k or 'trg_prj' in k or k.startswith('signal'):
                    pass
                elif k.startswith('model.'):
                    ckpt_final[k.replace('model.', '')] = v
                else:
                    ckpt_final[k] = v
            
            self.model.model.encoder.load_state_dict(ckpt_final)
            logger.info(f"load model from {pt_path}")
            for param in self.model.model.encoder.parameters():
                param.requires_grad = False
            logger.info("parameter freeze")
        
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
        win_size = crop_length // hop_length + 1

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
            total_len = len(spectrogram)

            outputs, hop_size = self._decoding(label_list, total_len, win_size, unit_time)
            self._token_sequence_to_files(outputs, total_len, hop_size, unit_time, save_path)

            os.remove(reserved_path)

    def _decoding(self, input_dict, total_len, win_size, unit_time):
        if self.config.experiment["decoding_overlap"]:
            hop_size = self.config.experiment["decoding_hop_size"]
            remove_end_size = self.config.experiment["remove_end_size"]

            inputs = dict()
            len_pad = (
                (math.ceil((total_len - win_size) / hop_size) * hop_size + win_size) - total_len
                if total_len > win_size
                else win_size - total_len
            )

            pad = torch.zeros((len_pad, input_dict["spec_seq"].shape[1])).to(self.kwargs["device"])
            inputs["spec_seq"] = torch.cat((input_dict["spec_seq"], pad), dim=0)

            outputs, next_prime = list(), list()
            last = False
            position = 0

            while position + win_size <= (total_len + len_pad):
                tmp_inputs = dict()
                for k, v in inputs.items():
                    tmp_inputs[k] = v[position : position + win_size].unsqueeze(0)

                tmp_inputs["dec_seq"] = (
                    torch.LongTensor([LABEL_DICT["<sos>"]] * 1).to(self.kwargs["device"]).unsqueeze(-1)
                )
                if len(next_prime):
                    tmp_inputs["dec_seq"] = torch.cat((tmp_inputs["dec_seq"], next_prime), dim=1)

                dec_seq = self.model.model.decoding(**tmp_inputs)
                dec_seq = dec_seq[0][1:-1]

                save_seq = list()
                next_prime = list()

                next_start = unit_time * hop_size
                remove_end = unit_time * (win_size - remove_end_size)
                for i, token in enumerate(dec_seq):
                    event = list()
                    # time token
                    if token < win_size:
                        time = float(LABEL_CLASS[token].replace("<time ", "").replace(">", ""))
                        if i == len(dec_seq) - 1:
                            continue
                        next_token = dec_seq[i + 1]

                        event.append(token)
                        # chord
                        if next_token >= ROOT_START and next_token <= ROOT_END:
                            quality_token = dec_seq[i + 2]
                            if quality_token >= QUALITY_START and quality_token <= QUALITY_END:
                                event.append(next_token)
                                event.append(quality_token)
                            else:
                                raise NotImplementedError("this should be chord quality token")

                        else:
                            raise NotImplementedError("this should be chord root token")
                    else:
                        continue

                    event = torch.stack(event)

                    # in last segment, save all
                    if (position + win_size) == (total_len + len_pad):
                        save_seq.append(event)
                        last = True
                        continue

                    # save sequence
                    if time < next_start:
                        save_seq.append(event)
                    # remove end sequence
                    elif time > remove_end:
                        continue
                    # next prime sequence
                    else:
                        new_time = time - next_start
                        tmp_event = event.clone()
                        tmp_event[0] = LABEL_DICT[f"<time {new_time:0.1f}>"]
                        next_prime.append(tmp_event)

                # initial tokens
                if not last:
                    initial_events = list()
                    if save_seq:
                        last_event = save_seq[-1].clone()
                        last_event[0] = LABEL_DICT[f"<time {0:0.1f}>"]
                        initial_events.append(last_event)
                    next_prime = initial_events + next_prime

                    if next_prime:
                        next_prime = torch.cat(next_prime).reshape(1, -1)

                outputs += [save_seq]
                position += hop_size

        else:
            raise NotImplementedError

        return outputs, hop_size

    def _token_sequence_to_files(self, outputs, total_len, hop_size, unit_time, save_path):
        last_time = round(total_len * unit_time, 1)
        chord_events = list()
        
        for i in range(len(outputs)):
            base_time = (i * hop_size) * unit_time
            for j in range(len(outputs[i])):
                time = round(float(LABEL_CLASS[outputs[i][j][0]].replace("<time ", "").replace(">", "")) + base_time, 1)
                root = LABEL_CLASS[outputs[i][j][1]]
                if root != "N":
                    label = root + ":" + LABEL_CLASS[outputs[i][j][2]]
                else:
                    label = "N"
                chord_events.append([time, label])

        # chord
        new_events = list()
        for i in chord_events:
            if new_events:
                if new_events[-1][-1] != i[-1]:
                    new_events.append(i)
            else:
                new_events.append(i)
        starts, ends, labels = list(), list(), list()
        for i in range(len(new_events)):
            start = new_events[i][0]
            label = new_events[i][1]
            if i == len(new_events) - 1:
                end = last_time
            else:
                end = new_events[i + 1][0]
            starts.append(start), ends.append(end), labels.append(label)

        lines = []
        for start, end, label in zip(starts, ends, labels):
            if start < end:
                lines.append("%.2f %.2f %s\n" % (start, end, label))

        # save lab file
        with open(save_path, "w") as f:
            for line in lines:
                f.write(line)       


if __name__ == "__main__":
    _run = MusicRun(hparams_dir=os.path.dirname(os.path.abspath(__file__)))
