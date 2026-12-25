"""B12 model definitions and the exact Chinese prompt used in training."""
import torch
from torch import nn
from torch.nn import functional as F


GENRES = (
    "Electronic", "Experimental", "Folk", "Hip-Hop",
    "Instrumental", "International", "Pop", "Rock",
)
CHOICES = "ABCDEFGH"
MARKER = "{AUDIO_FEATURES}"
QUESTION = (
    "音频特征如下。\n" + MARKER + "\n"
    "根据这段录音，在以下八个类别中选出一个主曲风，仅回答对应字母。\n"
    "A 电子，B 实验，C 民谣，D 嘻哈，E 器乐，F 国际音乐，G 流行，H 摇滚。"
)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def memory_peaks(device):
    if device.type != "cuda":
        return {}
    return {
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
    }


class MusicCrossAttention(nn.Module):
    """One low-rank, position-aware music attention block."""

    def __init__(self, hidden, feature_dim=32, rank=64, *, music_tokens=6):
        super().__init__()
        if feature_dim % 2 or min(rank, feature_dim) <= 0:
            raise ValueError("Expected positive attention rank and positive even input size")
        self.query = nn.Linear(hidden, rank, bias=False)
        self.key = nn.Linear(feature_dim, rank, bias=False)
        self.value = nn.Linear(feature_dim, rank, bias=False)
        self.output = nn.Linear(rank, hidden, bias=False)
        self.scale = rank ** -0.5
        self.gate = nn.Parameter(torch.tensor(0.1))
        positions = torch.arange(music_tokens)[:, None].float()
        frequencies = 10000 ** (-torch.arange(0, feature_dim, 2).float() / feature_dim)
        angles = positions * frequencies
        self.register_buffer("position", torch.stack((angles.sin(), angles.cos()), -1).flatten(-2))

    def forward(self, text, music):
        keys = self.key(music + self.position[:music.shape[1]])
        weights = (self.query(text) @ keys.transpose(1, 2)) * self.scale
        context = weights.softmax(-1) @ self.value(music)
        return text + (self.gate.tanh() * self.output(context)).to(text.dtype)


class QwenMusicHead(nn.Module):
    def __init__(self, arm, directory, dtype, seed, *, feature_dim=32, adapter_dim=None,
                 injection_from_end=2, music_tokens=6):
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.arm = arm
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        lm = AutoModelForCausalLM.from_pretrained(
            directory, local_files_only=True, torch_dtype=dtype, attn_implementation="sdpa",
        )
        self.decoder = lm.model.requires_grad_(False).eval()
        self.pad_id = self.tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = self.tokenizer.eos_token_id
        self.template = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": QUESTION}], tokenize=False, add_generation_prompt=True,
        )
        left, right = self.template.split(MARKER)
        self.register_buffer("before", torch.tensor(self.encode(left)))
        self.register_buffer("after", torch.tensor(self.encode(right)))
        prefix_ids = self.encode(self.template)
        candidates = []
        for letter in CHOICES:
            full_ids = self.encode(self.template + letter)
            if full_ids[:-1] != prefix_ids:
                raise ValueError(f"Candidate {letter} must be one token in its answer context")
            candidates.append(full_ids[-1])
        if len(set(candidates)) != len(CHOICES):
            raise ValueError("Each genre must map to a unique token")
        output_head = lm.get_output_embeddings()
        self.register_buffer("answer_weights", output_head.weight.detach()[candidates].clone())
        if output_head.bias is None:
            self.register_buffer("answer_bias", None)
        else:
            self.register_buffer("answer_bias", output_head.bias.detach()[candidates].clone())
        hidden = lm.config.hidden_size
        generator = torch.Generator().manual_seed(seed)
        self.task_prompt = nn.Parameter(torch.randn(8, hidden, generator=generator) * 0.02)
        if arm == "C":
            width = 128 if adapter_dim is None else adapter_dim
            self.project = nn.Sequential(nn.Linear(feature_dim, width), nn.GELU(), nn.Linear(width, hidden))
        if arm == "D":
            if not 1 <= injection_from_end <= len(self.decoder.layers):
                raise ValueError("Cross-attention must follow an existing decoder layer")
            self.injection_from_end = injection_from_end
            self.cross = MusicCrossAttention(hidden, feature_dim, 64 if adapter_dim is None else adapter_dim,
                                             music_tokens=music_tokens)
        elif injection_from_end != 2:
            raise ValueError("Injection position only applies to the cross-attention arm")

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def make_numeric_tokens(self, songs):
        if self.arm != "B":
            return None
        sequences = []
        for song in songs.tolist():
            rows = [" ".join(f"{n:.1f}" if n != 0 else "0.0" for n in row) for row in song]
            text = self.template.replace(MARKER, "\n".join(rows))
            sequences.append(torch.tensor(self.encode(text), dtype=torch.long))
        return sequences

    def forward(self, music, sequences=None):
        embed = self.decoder.get_input_embeddings()
        batch = music.size(0)
        prefix = self.task_prompt.to(embed.weight.dtype).expand(batch, -1, -1)
        if self.arm == "B":
            lengths = torch.tensor([len(s) for s in sequences], device=music.device)
            ids = nn.utils.rnn.pad_sequence(
                sequences, batch_first=True, padding_value=self.pad_id,
            ).to(music.device)
            inputs = torch.cat((prefix, embed(ids)), dim=1)
            lengths = lengths + prefix.shape[1]
        else:
            inputs = [prefix, embed(self.before).expand(batch, -1, -1)]
            if self.arm == "C":
                inputs.append(self.project(music).to(embed.weight.dtype))
            inputs.append(embed(self.after).expand(batch, -1, -1))
            inputs = torch.cat(inputs, dim=1)
            lengths = torch.full((batch,), inputs.shape[1], device=music.device)
        mask = torch.arange(inputs.shape[1], device=music.device)[None, :] < lengths[:, None]

        def inject_music(_module, _args, output):
            if isinstance(output, tuple):  # Transformers 4.x and 5.x layer return types differ.
                return (self.cross(output[0], music), *output[1:])
            return self.cross(output, music)

        hook = None
        if self.arm == "D":
            hook = self.decoder.layers[-self.injection_from_end].register_forward_hook(inject_music)
        try:
            result = self.decoder(inputs_embeds=inputs, attention_mask=mask, use_cache=False)
        finally:
            if hook is not None:
                hook.remove()
        last = result.last_hidden_state[torch.arange(batch, device=music.device), lengths - 1]
        scores = F.linear(last, self.answer_weights, self.answer_bias)
        return scores.float()



from types import SimpleNamespace
POOLS = {name:SimpleNamespace(feature_dim=768,adapter_dim=159) for name in ("E5a","E5b")}
class SegmentPool(nn.Module):
    """Same segment transform and readout. Only E5b learns relative segment scores."""

    def __init__(self, name):
        super().__init__()
        spec = POOLS[name]
        self.project = nn.Sequential(nn.Linear(spec.feature_dim, spec.adapter_dim), nn.GELU())
        self.out = nn.Linear(spec.adapter_dim, 8)
        self.score = None
        if name == "E5b":
            self.score = nn.Linear(spec.adapter_dim, 1, bias=False)
            nn.init.zeros_(self.score.weight)

    def encode(self, x):
        h = self.project(x)
        if self.score is None:
            return h.float().mean(dim=1), None
        alpha = self.score(h).float().softmax(dim=1)
        return (h.float() * alpha).sum(dim=1), alpha.squeeze(-1)

    def forward(self, x):
        return self.out(self.encode(x)[0])
