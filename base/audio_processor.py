import librosa
import torch
import torchaudio
import numpy as np
from madmom.audio.signal import Signal
from pysndfx import AudioEffectsChain
import os
import parselmouth
import random
import math
import pretty_midi as pm
import pyworld as pw
from base.spectrogram import torch_power_to_db, STFT
# from base.jointdc_model import JointDC
import miniaudio



class AudioProcessor:
    def __init__(self, device=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else device

    def load(self, path: str, sr: int = None, mono: bool = True, norm: bool = True):
        """[summary]

        Args:
            path (str): audio file path (wav, mp3, ...).
            sr (int, optional): sampling rate. Defaults to None.
            mono (bool, optional): convert signal to mono. Defaults to True.
            norm (bool, optional): Normalize the signal to [-1,+1]. Defaults to True.

        Returns:
            waveform (torch.FloatTensor): (C, T) where C = number of channels, T = number of samples
            sr (int): sampling rate
        """
        num_channels = 1 if mono else None
        sig = Signal(path, sample_rate=sr, dtype=np.float32, num_channels=num_channels, norm=norm)
        waveform = torch.from_numpy(np.array(sig))
        if sr is None:
            sr = sig.sample_rate
        if len(waveform.shape) == 1:
            waveform = waveform.unsqueeze(0)
        elif len(waveform.shape) == 2:
            waveform = waveform.permute(1, 0)

        return waveform, sr

    def pitch_shift(self, waveform: torch.FloatTensor, shift: float, semitone: bool = True):
        """[summary]

        Args:
            waveform (torch.FloatTensor): (C, T) where C = number of channels, T = number of samples
            shift (float): pitch shift factor
            semitone (bool, optional): if True, shift is semitone scale. if False, cent scale. Defaults to True.

        Returns:
            waveform (torch.FloatTensor): (C, T) where C = number of channels, T = number of samples
        """
        if shift == 0:
            return waveform

        if semitone:
            shift *= 100

        results = []
        fx = AudioEffectsChain()
        fx.pitch(shift)
        for i in range(len(waveform)):
            result = torch.from_numpy(fx(waveform[i].numpy()))
            # remove difference of num samples
            if result.shape[-1] > waveform.shape[-1]:
                result = result[: waveform.shape[-1]]
            elif result.shape[-1] < waveform.shape[-1]:
                result = torch.nn.functional.pad(result, (0, waveform.shape[-1] - result.shape[-1]))
            results.append(result)
        waveform = torch.stack(results)

        return waveform


    