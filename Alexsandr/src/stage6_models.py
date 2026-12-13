"""Qwen inference backends. Callers own caching and model lifetime."""

from time import perf_counter

from .stage5_models import cache_status, snapshot

PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
    'and the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n"
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class Qwen:
    def __init__(self, spec, device, offline, context):
        import torch
        import transformers

        started = perf_counter()
        path, download = snapshot(spec, offline or cache_status(spec))
        self.torch, self.device, self.context = torch, device, context
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            path, trust_remote_code=False, padding_side="left", local_files_only=True
        )
        dtype = (
            torch.float32
            if device == "cpu"
            else (
                torch.float16
                if spec.get("fp16") or not torch.cuda.is_bf16_supported()
                else torch.bfloat16
            )
        )
        self.model = (
            transformers.AutoModelForCausalLM.from_pretrained(
                path,
                dtype=dtype,
                local_files_only=True,
                trust_remote_code=False,
                attn_implementation="sdpa",
                use_safetensors=True,
            )
            .to(device)
            .eval()
        )
        self.identity = {
            "repo": spec["repo"],
            "revision": spec["revision"],
            "tokenizer_revision": spec["revision"],
            "device": device,
            "dtype": str(dtype),
            "backend": "transformers-sdpa",
            "quantization": None,
            "context": context,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
        }
        self.timing = {
            "snapshot_seconds": download,
            "load_seconds": perf_counter() - started - download,
        }

    def point(self, instruction, pairs):
        tok = self.tokenizer
        yes, no = (tok.convert_tokens_to_ids(word) for word in ("yes", "no"))
        if (
            yes == no
            or tok.encode("yes", add_special_tokens=False) != [yes]
            or (tok.encode("no", add_special_tokens=False) != [no])
        ):
            raise RuntimeError("Unexpected Qwen relevance token IDs")
        started = perf_counter()
        prefix, suffix = (tok.encode(t, add_special_tokens=False) for t in (PREFIX, SUFFIX))
        texts = [f"<Instruct>: {instruction}\n<Query>: {q}\n<Document>: {d}" for q, d in pairs]
        body = tok(texts, add_special_tokens=False)["input_ids"]
        sequences = [prefix + row + suffix for row in body]
        if max(map(len, sequences)) > self.context:
            raise ValueError("Pointwise input exceeds context budget")
        # Construct left padding explicitly to bypass the generic Transformers
        # recursive list-to-tensor conversion used by tokenizer.pad on Windows.
        width = max(map(len, sequences))
        sizes = [width - len(row) for row in sequences]
        inputs = {
            "input_ids": self.torch.tensor(
                [[tok.pad_token_id] * n + row for n, row in zip(sizes, sequences, strict=True)],
                dtype=self.torch.long,
                device=self.device,
            ),
            "attention_mask": self.torch.tensor(
                [[0] * n + [1] * (width - n) for n in sizes],
                dtype=self.torch.long,
                device=self.device,
            ),
        }
        tokenization = perf_counter() - started
        started = perf_counter()
        with self.torch.inference_mode():
            logits = self.model(**inputs, logits_to_keep=1, use_cache=False).logits[:, -1]
            logits = logits[:, [yes, no]].float()
            diff = logits[:, 0] - logits[:, 1]
            values = self.torch.cat((logits, diff[:, None], diff.sigmoid()[:, None]), dim=1)
            values = values.cpu().tolist()
        seconds = (perf_counter() - started) / len(pairs)
        return [
            {
                "yes": y,
                "no": n,
                "difference": d,
                "score": s,
                "input_tokens": len(seq),
                "seconds": seconds,
                "tokenization_seconds": tokenization / len(pairs),
                "yes_token_id": yes,
                "no_token_id": no,
            }
            for (y, n, d, s), seq in zip(values, sequences, strict=True)
        ]

    def generate(self, prompt, max_new_tokens):
        tok = self.tokenizer
        started = perf_counter()
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if not rendered.rstrip().endswith("</think>"):
            raise RuntimeError("Qwen chat template did not close the thinking block")
        inputs = tok(rendered, add_special_tokens=False, return_tensors="pt").to(self.device)
        n = inputs.input_ids.shape[1]
        if n + max_new_tokens > self.context:
            raise ValueError("Listwise input exceeds context budget")
        tokenization = perf_counter() - started
        started = perf_counter()
        with self.torch.inference_mode():
            result = self.model.generate(
                **inputs,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                max_new_tokens=max_new_tokens,
                pad_token_id=tok.eos_token_id,
            )
        output = result[0, n:].tolist()
        return {
            "text": tok.decode(output, skip_special_tokens=True),
            "input_tokens": n,
            "output_tokens": len(output),
            "seconds": perf_counter() - started,
            "tokenization_seconds": tokenization,
            "truncated": len(output) == max_new_tokens and output[-1] not in self.eos_ids(),
        }

    def eos_ids(self):
        value = self.model.generation_config.eos_token_id
        return value if isinstance(value, list) else [value]
