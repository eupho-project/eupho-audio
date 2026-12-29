"""One offline OpenMOSS model, one visible Ascend device. Never load speaker models."""

import sys
from importlib import import_module
from pathlib import Path
from typing import Any, NamedTuple, cast

from modules.asr.prepare import check_snapshot, snapshot
from modules.asr.processor import MAX_BATCH, WINDOW, check_prefix
from modules.asr.quality import Reason, WindowError, check_token_loop, check_tokens

CANN = Path("/usr/local/Ascend/cann")
PROMPT = (
    "请将音频忠实转写为原语言文本，每句话单独一段，保留语气词和重复。"
    "每一段需以起始时间戳和说话人编号（[S01]、[S02]、[S03]…）开头，"
    "正文为对应的语音内容，并在段末标注结束时间戳，以清晰标明该段语音范围。"
)


class Generation(NamedTuple):
    text: str | None
    reason: Reason | None
    tokens: int


class Stops:
    """Return a per-row stop mask, never truncate other rows on error or EOS."""

    def __init__(self, model: "Moss", width: int, clips: list[bytes]):
        self.model = model
        self.width = width
        self.eos = model.model.generation_config.eos_token_id
        self.frames = [len(c) // 2 for c in clips]
        self.budgets = [max(128, 64 + (len(c) + 999) // 1000) for c in clips]
        self.failures: dict[int, tuple[Reason, int]] = {}

    def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
        count = input_ids.shape[1] - self.width
        if count >= max(self.budgets) or (count % 64 and count not in self.budgets):
            return False
        stop = [count >= b or i in self.failures for i, b in enumerate(self.budgets)]
        if not count % 64 and not all(stop):
            rows: list[list[int]] = (
                [input_ids[0, self.width :].tolist()]
                if len(stop) == 1
                else input_ids[:, self.width :].tolist()
            )
            for i, ids in enumerate(rows):
                if stop[i] or self.eos in ids:
                    continue
                try:
                    check_token_loop(ids)
                    check_prefix(
                        self.model.processor.tokenizer.decode(
                            ids, skip_special_tokens=True
                        ),
                        self.frames[i],
                    )
                except WindowError as exc:
                    self.failures[i] = (exc.reason, count)
                    stop[i] = True
        if len(stop) == 1:
            return stop[0]
        return (
            input_ids.new_tensor(stop, dtype=self.model.torch.bool)
            if any(stop)
            else False
        )

    def finish(self, i: int, ids: list[int]) -> Generation:
        ids = ids[: self.budgets[i]]
        if self.eos in ids:
            ids = ids[: ids.index(self.eos) + 1]
        if i in self.failures:
            reason, count = self.failures[i]
            return Generation(None, reason, count)
        try:
            check_tokens(ids, self.eos, self.budgets[i])
            return Generation(
                self.model.processor.tokenizer.decode(ids, skip_special_tokens=True),
                None,
                len(ids),
            )
        except WindowError as exc:
            return Generation(None, exc.reason, len(ids))


class Moss:
    def __init__(self) -> None:
        root = snapshot()
        check_snapshot(root)
        sys.path.extend(
            str(CANN / path)
            for path in ("python/site-packages", "opp/built-in/op_impl/ai_core/tbe")
        )
        self.torch = torch = import_module("torch")
        import_module("torch_npu")
        hf = import_module("transformers")
        if torch.npu.device_count() != 1:
            raise RuntimeError("expected one visible Ascend device")
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        torch.set_grad_enabled(False)
        torch.npu.set_device(0)
        torch.npu.set_compile_mode(jit_compile=False)
        torch.npu.set_per_process_memory_fraction(0.14, 0)
        if torch.npu.mem_get_info(0)[0] < 8 << 30:
            raise RuntimeError("insufficient free device memory")
        # The audited snapshot includes the upstream processor, model and config code.
        self.processor = hf.AutoProcessor.from_pretrained(
            str(root), local_files_only=True, trust_remote_code=True
        )
        self.model = (
            hf.AutoModelForCausalLM.from_pretrained(
                str(root),
                local_files_only=True,
                trust_remote_code=True,
                use_safetensors=True,
                dtype=torch.bfloat16,
                attn_implementation="eager",
            )
            .to("npu:0")
            .eval()
        )
        torch.npu.synchronize()
        if not all(p.device.type == "npu" for p in self.model.parameters()):
            raise RuntimeError("unexpected model placement")
        self.prompt = self.processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio", "audio": "window.wav"},
                        {"type": "text", "text": PROMPT},
                    ],
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
        )

    def transcribe_batch(self, clips: list[bytes]) -> list[Generation]:
        if not 1 <= len(clips) <= MAX_BATCH or any(
            not 0 < len(c) <= 2 * WINDOW or len(c) % 2 for c in clips
        ):
            raise ValueError("invalid ASR batch")
        torch = self.torch
        samples = [
            torch.frombuffer(bytearray(c), dtype=torch.int16).float() / 32768
            for c in clips
        ]
        single = len(clips) == 1
        inputs = self.processor(
            text=self.prompt if single else [self.prompt] * len(clips),
            audio=samples,
            return_tensors="pt",
        )
        if not single:
            if inputs["audio_chunk_mapping"].tolist() != list(range(len(clips))):
                raise ValueError("expected one audio chunk per row")
            # The pinned processor right-pads. Align the last real token of each
            # prompt with the last column used by decoder-only generation.
            width = inputs["input_ids"].shape[1]
            for i, n in enumerate(inputs["attention_mask"].sum(1).tolist()):
                if n < width:
                    for name in ("input_ids", "attention_mask"):
                        inputs[name][i] = inputs[name][i].roll(width - n)
        inputs = inputs.to("npu:0")
        width = inputs["input_ids"].shape[1]
        stop = Stops(self, width, clips)
        try:
            ids = self.model.generate(
                **inputs,
                max_new_tokens=max(stop.budgets),
                do_sample=False,
                stopping_criteria=[stop],
            )
            if ids.shape[0] != len(clips):
                raise ValueError("unexpected batch output size")
            if single:
                return [
                    stop.finish(0, [] if stop.failures else ids[0, width:].tolist())
                ]
            return [
                stop.finish(i, row) for i, row in enumerate(ids[:, width:].tolist())
            ]
        finally:
            # Some Transformers backends retain the previous call's KV cache.
            cast(dict[str, Any], vars(self.model)).pop("_cache", None)

    def transcribe(self, pcm: bytes) -> str:
        (result,) = self.transcribe_batch([pcm])
        if result.reason is not None:
            raise WindowError(result.reason)
        assert result.text is not None
        return result.text
