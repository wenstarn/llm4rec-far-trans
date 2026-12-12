"""Controlled, versioned metadata rewrites for Stage 5.1."""

import json
import re
import unicodedata
from time import perf_counter

from ..stage0_data import digest
from ..stage5_models import Qwen, cached_batches

PROMPT = """Write one short English description using every supplied field.
Keep the full name and each given value. Add no information. Output only sentences.
Example fields:
Name: Sample PLC
Category: Stock
Subcategory: Large Cap
Sector: Industrials
Industry: Machinery
Market: XLON
Example answer: Sample PLC is a Stock in the Large Cap subcategory. Its sector is Industrials, its industry is Machinery, and its recorded market is XLON.
Now describe these fields:
"""
RETRY = """Write one sentence per supplied field. Copy the full value after 'is'.
Use this format for the name and each field that appears in the input.
Example fields:
Name: Sample PLC
Category: Stock
Market: XLON
Example answer: The asset name is Sample PLC. The category is Stock. The market is XLON.
Now write the sentences for these fields:
"""
PARSER_VERSION = 1
VALIDATOR_VERSION = 3
MAX_TOKENS = 128
FIELDS = ("name", "category", "subcategory", "sector", "industry", "market")
CONNECTIVES = frozenset(
    [
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "has",
        "have",
        "its",
        "it",
        "this",
        "asset",
        "security",
        "financial",
        "name",
        "named",
        "category",
        "subcategory",
        "sector",
        "industry",
        "market",
        "recorded",
        "listed",
        "classified",
        "classification",
        "belongs",
        "falls",
        "into",
        "under",
        "in",
        "on",
        "as",
        "of",
        "with",
        "and",
        "for",
        "at",
        "known",
        "identified",
        "designated",
        "registered",
        "grouped",
        "traded",
        "type",
        "class",
        "according",
        "to",
        "within",
        "associated",
        "categorized",
        "categorised",
        "which",
        "that",
        "both",
        "described",
        "considered",
        "represents",
        "falling",
    ]
)
ALIASES = {
    "category": {
        "Stock": ("equity", "share", "shares", "stocks"),
        "Bond": ("bonds", "debt security"),
    }
}
ADVICE = re.compile(
    r"\b(?:should (?:buy|sell|invest)|recommend\w*|strong buy|buy now|sell now|"
    r"investment opportunity|price target|guaranteed returns?)\b",
    re.IGNORECASE,
)


def facts(source):
    fields = json.loads(source)
    return {key: fields[key] for key in FIELDS if fields.get(key) not in (None, "", "unknown")}


def template(source):
    fields = facts(source)
    name = fields.pop("name", "")
    category = fields.pop("category", "")
    head = (
        f"{name} is classified as {category}"
        if name and category
        else name or (f"The recorded category is {category}" if category else "")
    )
    sentences = ([head] if head else []) + [
        f"The recorded {field} is {value}" for field, value in fields.items()
    ]
    return " ".join(sentence.rstrip(".") + "." for sentence in sentences) or source


def normalized(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("&", " and ")
    text = re.sub(r"(?<=\w)['’](?=\w)", "", text)
    return " ".join(re.findall(r"[^\W_]+", text))


def validate(source, raw, complete):
    fields = facts(source)
    parsed = " ".join(raw.split()).strip()
    normalized_text = normalized(parsed)
    residual = f" {normalized_text} "
    reasons = []
    if not parsed:
        reasons.append("empty")
    if not complete or (parsed and not re.search(r'[.!?][”"\x27)]*$', parsed)):
        reasons.append("truncated")
    if len(parsed.split()) > max(65, len(" ".join(fields.values()).split()) + 32):
        reasons.append("length")
    if re.search(
        r"</?think\b|\b(?:let me think|thinking process|we need to)\b", raw, re.IGNORECASE
    ):
        reasons.append("reasoning")
    if re.search(
        r"[{}<>]|^\s*(?:```|[-*#]\s|input:|example|name:|description:)", raw, re.IGNORECASE
    ):
        reasons.append("format_or_echo")
    if "\ufffd" in raw or any(unicodedata.category(c) == "Cc" and not c.isspace() for c in raw):
        reasons.append("damaged_text")
    phrases = {
        field: [normalized(variant) for variant in (value, *ALIASES.get(field, {}).get(value, ()))]
        for field, value in fields.items()
    }
    name = phrases.get("name", [""])[0]
    without_name = residual.replace(f" {name} ", " ") if name else residual
    for field, variants in phrases.items():
        scope = residual if field == "name" else without_name
        if not any(variant and f" {variant} " in scope for variant in variants):
            reasons.append(f"missing_{field}")
    for field in FIELDS[1:]:
        bindings = list(re.finditer(rf"\b{field} (?:is|are) (?:an? |the )?", without_name))
        variants = phrases.get(field, ())
        if any(
            not any((without_name[b.end() :] + " ").startswith(value + " ") for value in variants)
            for b in bindings
        ):
            reasons.append(f"contradictory_{field}")
        if re.search(rf"\bis {field}\b", without_name) and not re.search(
            rf"\bis {field} (?:is|and)\b", without_name
        ):
            reasons.append(f"reversed_{field}")
        for postfix in re.finditer(rf"\b{field}\b(?! (?:is|are)\b)", without_name):
            preceding = without_name[: postfix.start()]
            if not any(preceding.endswith(f" {value} ") for value in variants):
                reasons.append(f"unverified_{field}_binding")
                break
    category_claims = re.finditer(r"\b(?:is classified as|is) an? ", without_name)
    if any(
        not any(
            (without_name[b.end() :] + " ").startswith(value + " ")
            for value in phrases.get("category", ())
        )
        for b in category_claims
    ):
        reasons.append("contradictory_category")
    residual = without_name
    for variant in sorted(
        {v for field, values in phrases.items() if field != "name" for v in values if v},
        key=lambda v: (-len(v), v),
    ):
        match = f" {variant} "
        while match in residual:
            residual = residual.replace(match, " ")
    numbers = re.findall(r"\d+(?:[.,:/-]\d+)*", parsed)
    source_numbers = {
        number for value in fields.values() for number in re.findall(r"\d+(?:[.,:/-]\d+)*", value)
    }
    if set(numbers) - source_numbers or any(
        symbol in parsed and not any(symbol in value for value in fields.values())
        for symbol in "%$€£"
    ):
        reasons.append("unsupported_number")
    if ADVICE.search(residual):
        reasons.append("investment_advice")
    novel = sorted(set(residual.split()) - CONNECTIVES)
    warnings = {"novel_content_words": novel}
    if set(novel) - {"documented", "information", "metadata", "provided"}:
        reasons.append("unverified_claim")
    source_words = set(normalized(" ".join(fields.values())).split())
    warnings["lexical_overlap"] = len(source_words & set(normalized_text.split())) / (
        len(source_words) or 1
    )
    warnings["length_ratio"] = len(parsed.split()) / max(1, len(source.split()))
    return parsed, reasons, warnings


def decode_completion(tokenizer, tokens, eos):
    stop = set(eos if isinstance(eos, (list, tuple)) else [eos])
    end = next((index for index, token in enumerate(tokens) if token in stop), len(tokens))
    continuation = tokens[:end]
    return {
        "raw": tokenizer.decode(continuation, skip_special_tokens=False).strip(),
        "text": tokenizer.decode(continuation, skip_special_tokens=True).strip(),
        "complete": end < len(tokens),
        "output_tokens": end,
    }


class Generator(Qwen):
    def generate(self, prompts, max_tokens):
        self.load()
        torch, tokenizer = self.torch, self.tokenizer
        chat = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for prompt in prompts
        ]
        inputs = tokenizer(chat, padding=True, add_special_tokens=False, return_tensors="pt").to(
            self.device
        )
        width = inputs.input_ids.shape[1]
        if width + max_tokens > self.spec["max_length"]:
            raise ValueError("Description prompt exceeds context budget")
        started = perf_counter()
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
        eos = self.model.generation_config.eos_token_id
        seconds = (perf_counter() - started) / len(prompts)
        return [
            dict(decode_completion(tokenizer, row, eos), input_tokens=count, seconds=seconds)
            for row, count in zip(
                output[:, width:].cpu().tolist(),
                inputs.attention_mask.sum(dim=1).cpu().tolist(),
                strict=True,
            )
        ]


def descriptions(out, generator, texts, budget, *, prompt=PROMPT):
    settings = dict(
        generator.settings,
        prompt_hash=digest([prompt, RETRY]),
        parser_version=PARSER_VERSION,
        validator_version=VALIDATOR_VERSION,
        max_new_tokens=MAX_TOKENS,
    )

    def generate(batch):
        attempts = [[] for _ in batch]
        pending = list(range(len(batch)))
        for prefix in (prompt, RETRY):
            budget()
            prompts = [
                prefix
                + "\n".join(f"{key.title()}: {value}" for key, value in facts(batch[i]).items())
                + "\nDescription:"
                for i in pending
            ]
            for index, rendered, row in zip(
                pending, prompts, generator.generate(prompts, MAX_TOKENS), strict=True
            ):
                parsed, reasons, warnings = validate(batch[index], row["text"], row["complete"])
                if re.search(r"</?think\b|<\|", row["raw"], re.IGNORECASE):
                    reasons.append("unexpected_special_token")
                attempts[index].append(
                    dict(row, prompt=rendered, parsed=parsed, reasons=reasons, warnings=warnings)
                )
            pending = [i for i in pending if attempts[i][-1]["reasons"]]
            if not pending:
                break
        return [
            {
                "source_text_hash": digest(source),
                "description": source if rows[-1]["reasons"] else rows[-1]["parsed"],
                "fallback": bool(rows[-1]["reasons"]),
                "attempts": rows,
            }
            for source, rows in zip(batch, attempts, strict=True)
        ]

    return cached_batches(out, texts, settings, generate, "descriptions", budget)
