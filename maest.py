"""MAEST-5s implementation of the frozen front end through block seven."""
import json, torch
from torch import nn
from torch.nn import functional as F
def read(p):return json.loads(p.read_text("utf8"))

class MAEST(nn.Module):
    """HF AST weights. Stop at block seven and concatenate CLS, DIST and the patch mean."""

    def __init__(self, folder):
        super().__init__()
        from transformers import ASTForAudioClassification
        from transformers.audio_utils import mel_filter_bank, window_function

        self.folder = folder
        cfg = read(folder / "preprocessor_config.json")
        if ([cfg[k] for k in ("n_fft", "hop_length", "num_mel_bins", "max_length",
                               "sampling_rate", "log_compression", "do_normalize")]
                != [512, 256, 96, 316, 16000, "logC", True]):
            raise ValueError("Unexpected MAEST front end")
        self.offset, self.scale = cfg["mean"], 2 * cfg["std"]
        # Same centered constant-padded Hann transform and Slaney filter bank as the
        # pinned HF front end. Use its FFT/accumulation precision, including the c64 cast.
        win = window_function(window_length=512, name="hann")
        mel = mel_filter_bank(num_frequency_bins=257, num_mel_filters=96, min_frequency=0,
                              max_frequency=8000, sampling_rate=16000, norm="slaney", mel_scale="slaney")
        self.register_buffer("window", torch.from_numpy(win).double())
        self.register_buffer("mel", torch.from_numpy(mel).double())
        model, info = ASTForAudioClassification.from_pretrained(
            str(folder), local_files_only=True, use_safetensors=True, attn_implementation="sdpa",
            output_loading_info=True)
        if any(info[k] for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"Unexpected MAEST state: {info}")
        self.model = model.audio_spectrogram_transformer
        if len(self.model.encoder.layer) != 12 or self.model.config.hidden_size != 768:
            raise ValueError("MAEST depth or feature dimension changed")

    def frontend(self, samples):
        f = torch.stft(samples.double(), n_fft=512, hop_length=256, window=self.window,
                       center=True, pad_mode="constant", return_complex=True)
        power = torch.view_as_real(f.to(torch.complex64)).double().square().sum(-1)
        mel = power.transpose(1, 2) @ self.mel
        log = torch.log10(1. + 10000. * mel.clamp_min(1e-30)).float()
        if log.shape[1:] != (313, 96):
            raise ValueError(f"MAEST: expected a 5 s segment, got {log.shape}")
        return (F.pad(log, (0, 0, 0, 3)) - self.offset) / self.scale

    @staticmethod
    def concat(hidden):
        if hidden.shape[1:] != (281, 768):
            raise ValueError(f"MAEST: unexpected token shape {hidden.shape}")
        return torch.cat([hidden[:, 0], hidden[:, 1], hidden[:, 2:].mean(1)], dim=1)

    def forward(self, samples):
        hidden = self.model.embeddings(self.frontend(samples))
        for i in range(7):
            hidden = self.model.encoder.layer[i](hidden)[0]
        return self.concat(hidden)
