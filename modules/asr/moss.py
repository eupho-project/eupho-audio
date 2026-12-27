"""One offline OpenMOSS model, one visible Ascend device. Never load speaker models."""

import sys
from importlib import import_module
from pathlib import Path
from typing import Any, cast

from modules.asr.prepare import check_snapshot, snapshot

CANN = Path("/usr/local/Ascend/cann")
PROMPT = (
    "请将音频忠实转写为原语言文本，每句话单独一段，保留语气词和重复。"
    "每一段需以起始时间戳和说话人编号（[S01]、[S02]、[S03]…）开头，"
    "正文为对应的语音内容，并在段末标注结束时间戳，以清晰标明该段语音范围。"
)


class Incomplete(Exception):
    """Generation hit a limit. Do not publish a partial transcript."""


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

    def transcribe(self, pcm: bytes) -> str:
        torch = self.torch
        samples = torch.frombuffer(bytearray(pcm), dtype=torch.int16).float() / 32768
        inputs = self.processor(
            text=self.prompt, audio=[samples], return_tensors="pt"
        ).to("npu:0")
        budget = max(128, 64 + (len(pcm) + 999) // 1000)
        try:
            ids = self.model.generate(**inputs, max_new_tokens=budget, do_sample=False)
            new = ids[0, inputs["input_ids"].shape[1] :]
            if (
                not new.numel()
                or new[-1].item() != self.model.generation_config.eos_token_id
            ):
                raise Incomplete
            return str(self.processor.tokenizer.decode(new, skip_special_tokens=True))
        finally:
            # Some Transformers backends retain the previous call's KV cache.
            cast(dict[str, Any], vars(self.model)).pop("_cache", None)
