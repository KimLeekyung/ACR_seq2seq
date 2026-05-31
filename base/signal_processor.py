import torch
import numpy as np
import torch.nn as nn
from torch.nn.functional import conv1d
from scipy.signal import get_window

from base.utils import eval_


class SignalProcessor(torch.nn.Module):
    def __init__(self, config):
        super(SignalProcessor, self).__init__()
        self.config = config
        self.data_config = config.data_io
        self.label_type = config.data_io["dataset"]["label_type"]
        self.spec_type = config.data_io["preprocess"][self.label_type]["spec_type"]        
        self.sr = config.data_io["preprocess"][self.label_type]["sr"]
        self.frame_length = eval_(config.data_io["preprocess"][self.label_type]["frame_length"])
        self.hop_length = eval_(config.data_io["preprocess"][self.label_type]["hop_length"])

        if config.data_io["preprocess"][self.label_type].get("modify_hop_length"):
            self.hop_length = config.data_io["preprocess"][self.label_type]["modify_hop_length"]

        spec_args = config.signal_processor[self.spec_type]

        # Signal processing layer
        if self.spec_type == "cqt":
            self.layer = CqtLayer(sr=self.sr, hop_length=self.hop_length, **spec_args)

    @torch.no_grad()
    def forward(self, waveform, **kargs):
        return self.layer(waveform, **kargs)

class CqtLayer(torch.nn.Module):
    def __init__(
        self,
        sr=22050,
        hop_length=512,
        fmin=32.70,
        fmax=None,
        n_bins=84,
        bins_per_octave=12,
        norm=1,
        window="hann",
        center=True,
        pad_mode="reflect",
        trainable=False,
        output_format="Magnitude",
        drop_last_frame=False,
        apply_log=False,
    ):
        super(CqtLayer, self).__init__()
        self.trainable = trainable
        self.hop_length = hop_length
        self.center = center
        self.pad_mode = pad_mode
        self.output_format = output_format
        self.drop_last_frame = drop_last_frame
        self.apply_log = apply_log

        # creating kernels for CQT
        Q = 1 / (2 ** (1 / bins_per_octave) - 1)
        self.cqt_kernels, self.kernal_width, self.lengths = create_cqt_kernels(Q, sr, fmin, n_bins, bins_per_octave, norm, window, fmax)
        self.cqt_kernels_real = torch.tensor(self.cqt_kernels.real).unsqueeze(1)
        self.cqt_kernels_imag = torch.tensor(self.cqt_kernels.imag).unsqueeze(1)
        if trainable == True:
            self.cqt_kernels_real = torch.nn.Parameter(self.cqt_kernels_real)
            self.cqt_kernels_imag = torch.nn.Parameter(self.cqt_kernels_imag)

    def forward(self, x, batch_first=False):
        if len(x.shape) == 3:
            """[batch, num_channels, length]"""
            batch_first = True
            batch_size, num_channels = x.shape[0], x.shape[1]
            x = x.reshape(-1, x.shape[-1])
        if self.drop_last_frame:
            x = x[:, :-1]
        x = broadcast_dim(x)
        if self.center:
            if self.pad_mode == "constant":
                padding = nn.ConstantPad1d(self.kernal_width // 2, 0)
            elif self.pad_mode == "reflect":
                padding = nn.ReflectionPad1d(self.kernal_width // 2)

            x = padding(x)

        self.device = x.device
        self.cqt_kernels_real, self.cqt_kernels_imag, self.lengths = self.cqt_kernels_real.to(self.device), self.cqt_kernels_imag.to(self.device), self.lengths.to(self.device)

        # CQT
        CQT_real = conv1d(x, self.cqt_kernels_real, stride=self.hop_length) * torch.sqrt(self.lengths.view(-1, 1))
        CQT_imag = -conv1d(x, self.cqt_kernels_imag, stride=self.hop_length) * torch.sqrt(self.lengths.view(-1, 1))

        if self.output_format == "Magnitude":
            if self.trainable == False:
                # Getting CQT Amplitude
                CQT = torch.sqrt(CQT_real.pow(2) + CQT_imag.pow(2))
            else:
                CQT = torch.sqrt(CQT_real.pow(2) + CQT_imag.pow(2) + 1e-8)

            if batch_first:
                """[batch, num_channels, frequency, length]"""
                CQT = CQT.reshape(batch_size, num_channels, CQT.shape[1], CQT.shape[2])

            if self.apply_log:
                CQT = spec_log(CQT)
            return CQT

        elif self.output_format == "Complex":
            return torch.stack((CQT_real, CQT_imag), -1)

        elif self.output_format == "Phase":
            phase_real = torch.cos(torch.atan2(CQT_imag, CQT_real))
            phase_imag = torch.sin(torch.atan2(CQT_imag, CQT_real))
            return torch.stack((phase_real, phase_imag), -1)
        
def broadcast_dim(x):
    """
    Auto broadcast input so that it can fits into a Conv1d
    """
    if x.dim() == 2:
        x = x[:, None, :]
    elif x.dim() == 1:
        x = x[None, None, :]
    elif x.dim() == 3:
        pass
    else:
        raise ValueError("Only support input with shape = (batch, len) or shape = (len)")
    return x

def create_cqt_kernels(Q, fs, fmin, n_bins=84, bins_per_octave=12, norm=1, window="hann", fmax=None, topbin_check=True):
    """
    Automatically create CQT kernels and convert it to frequency domain
    """
    fftLen = 2 ** int(np.ceil(np.log2(np.ceil(Q * fs / fmin))))
    if (fmax != None) and (n_bins == None):
        n_bins = np.ceil(bins_per_octave * np.log2(fmax / fmin))  # Calculate the number of bins
        freqs = fmin * 2.0 ** (np.r_[0:n_bins] / np.float64(bins_per_octave))
    elif (fmax == None) and (n_bins != None):
        freqs = fmin * 2.0 ** (np.r_[0:n_bins] / np.float64(bins_per_octave))
    else:
        import warnings

        warnings.warn("If fmax is given, n_bins will be ignored", SyntaxWarning)
        n_bins = np.ceil(bins_per_octave * np.log2(fmax / fmin))  # Calculate the number of bins
        freqs = fmin * 2.0 ** (np.r_[0:n_bins] / np.float(bins_per_octave))
    if np.max(freqs) > fs / 2 and topbin_check == True:
        raise ValueError("The top bin {}Hz has exceeded the Nyquist frequency, please reduce the n_bins".format(np.max(freqs)))
    tempKernel = np.zeros((int(n_bins), int(fftLen)), dtype=np.complex64)
    specKernel = np.zeros((int(n_bins), int(fftLen)), dtype=np.complex64)
    for k in range(0, int(n_bins)):
        freq = freqs[k]
        l = np.ceil(Q * fs / freq)
        lenghts = np.ceil(Q * fs / freqs)
        # Centering the kernels
        if l % 2 == 1:  # pad more zeros on RHS
            start = int(np.ceil(fftLen / 2.0 - l / 2.0)) - 1
        else:
            start = int(np.ceil(fftLen / 2.0 - l / 2.0))
        sig = get_window(window, int(l), fftbins=True) * np.exp(np.r_[-l // 2 : l // 2] * 1j * 2 * np.pi * freq / fs) / l
        if norm:  # Normalizing the filter # Trying to normalize like librosa
            tempKernel[k, start : start + int(l)] = sig / np.linalg.norm(sig, norm)
        else:
            tempKernel[k, start : start + int(l)] = sig
    return tempKernel, fftLen, torch.tensor(lenghts).float()
        
def spec_log(spec, amin=1e-6):
    return torch.log(torch.clamp(spec, min=amin))


