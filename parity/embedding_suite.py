#!/usr/bin/env python3
"""Compare a server's embeddings and reranking scores with llama.cpp's library, bit for bit.

llama-server can't be compared this closely: it computes at least 2 tokens at once when it makes embeddings, and how many are
computed together changes llama.cpp's last digits. Here llama.cpp gets one token at a time, as in the other exact checks.

  llama-blood-server -m MODEL --embeddings --pooling none --port 8080      then   embedding_suite.py -m MODEL --pooling none
  llama-blood-server -m MODEL --reranking --port 8080                      then   embedding_suite.py -m MODEL --pooling rank

`--pooling` is `none`, `last` or `rank`. The other kinds are made from the vectors that `none` returns.

Models that see a whole text at once, such as BERT, are compared with llama.cpp reading the text as one batch. They can use
`mean` and `cls` too.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request

import numpy as np

TEXTS = [
    "Once upon a time", "The sea is deep and blue.", "café 🦜", "a", " ", "1 + 1 = 2\n\n\tThen what?",
    "Lily and Tom went to the park to play with a big red ball, but the ball was gone and they were sad. " * 6,
]
QUERIES = ["What is deep?", "ball", "{document}"]


WHOLE = {"bert", "nomic-bert", "nomic-bert-moe", "jina-bert-v2", "jina-bert-v3", "neo-bert", "modern-bert", "eurobert", "gemma-embedding", "gemma-embedding2", "llama-embed"}
POOLING = {"none": 0, "mean": 1, "cls": 2, "last": 3, "rank": 4}


class Reference:
    """llama.cpp, reading one token at a time."""

    def __init__(self, model: str, pooling: str, ctx: int) -> None:
        import llama_cpp as lc  # type: ignore

        self.lc = lc
        self.ranks = pooling == "rank"
        def load(size: int, kind: int) -> object:
            return lc.Llama(model_path=model, n_ctx=ctx, n_batch=size, n_ubatch=size, embedding=True, pooling_type=kind, type_k=0, type_v=0, verbose=False,
                            yarn_ext_factor=-1.0, yarn_attn_factor=-1.0, yarn_beta_fast=-1.0, yarn_beta_slow=-1.0)

        self.llm = load(64, 4 if self.ranks else 0)
        self.whole = self.llm.metadata["general.architecture"] in WHOLE
        self.pooled = self.whole and pooling != "none"
        if self.whole:
            self.llm.close()
            self.llm = load(ctx, POOLING[pooling])
        self.format = self.llm.metadata.get("tokenizer.chat_template.rerank")

    def tokens(self, text: str) -> list[int]:
        # Like llama-server, no BOS before a reranking prompt.
        return self.llm.tokenize(text.encode(), add_bos=not self.ranks, special=True)

    def pair(self, query: str, document: str) -> list[int]:
        """What llama-server makes of a query and a document for a model without a template for it."""
        lc, vocab = self.lc, self.llm._model.vocab
        first, end, sep = lc.llama_vocab_bos(vocab), lc.llama_vocab_eos(vocab), lc.llama_vocab_sep(vocab)
        end = sep if end == -1 else end
        plain = [self.llm._model.tokenize(text.encode(), False, False) for text in (query, document)]
        ends = [end] if lc.llama_vocab_get_add_eos(vocab) else []
        middle = [sep] if lc.llama_vocab_get_add_sep(vocab) else []
        return ([first] if lc.llama_vocab_get_add_bos(vocab) else []) + plain[0] + ends + middle + plain[1] + ends

    def states(self, tokens: list[int]) -> np.ndarray:
        """`each`, or the whole text's vector or scores if the model gives only that."""
        return self.at_once(tokens) if self.whole else self.each(tokens)

    def at_once(self, tokens: list[int]) -> np.ndarray:
        lc, ctx = self.lc, self.llm.ctx
        batch = lc.llama_batch_init(len(tokens), 0, 1)
        batch.n_tokens = len(tokens)
        for i, t in enumerate(tokens):
            batch.token[i], batch.pos[i], batch.n_seq_id[i], batch.logits[i] = t, i, 1, 1
            batch.seq_id[i][0] = 0
        if lc.llama_decode(ctx, batch) != 0:
            raise RuntimeError("llama_decode failed")
        width = lc.llama_model_n_cls_out(self.llm.model) if self.ranks else lc.llama_model_n_embd_out(self.llm.model)
        rows = 1 if self.pooled else len(tokens)
        found = lc.llama_get_embeddings_seq(ctx, 0) if self.pooled else lc.llama_get_embeddings(ctx)
        out = np.ctypeslib.as_array(found, shape=(rows, width)).copy()
        lc.llama_batch_free(batch)
        return out

    def each(self, tokens: list[int]) -> np.ndarray:
        """The state after each token, or for reranking the scores."""
        lc, ctx = self.lc, self.llm.ctx
        lc.llama_memory_clear(lc.llama_get_memory(ctx), True)
        batch = lc.llama_batch_init(1, 0, 1)
        width = lc.llama_model_n_cls_out(self.llm.model) if self.ranks else lc.llama_model_n_embd_out(self.llm.model)
        rows = []
        for i, t in enumerate(tokens):
            batch.n_tokens = 1
            batch.token[0], batch.pos[0], batch.n_seq_id[0], batch.logits[0] = t, i, 1, 1
            batch.seq_id[0][0] = 0
            if lc.llama_decode(ctx, batch) != 0:
                raise RuntimeError(f"llama_decode failed at token {i}")
            row = lc.llama_get_embeddings_seq(ctx, 0) if self.ranks else lc.llama_get_embeddings_ith(ctx, 0)
            rows.append(np.ctypeslib.as_array(row, shape=(width,)).copy())
        lc.llama_batch_free(batch)
        return np.stack(rows)


def ask(url: str, path: str, body: dict) -> object:
    data = json.dumps(body).encode()
    request = urllib.request.Request(url + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as reply:
        return json.load(reply)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-m", "--model", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--pooling", choices=list(POOLING), required=True)
    ap.add_argument("--n-ctx", type=int, default=512)
    args = ap.parse_args()
    ref = Reference(args.model, args.pooling, args.n_ctx)
    if args.pooling in ("mean", "cls") and not ref.whole:
        raise ValueError("Models that read one token after another are compared with `none`, `last` or `rank`")
    cases = values = same = left_out = 0
    furthest = 0.0

    def compare(what: str, want: np.ndarray, got: object) -> None:
        nonlocal cases, values, same, furthest
        have = np.asarray(got, dtype=np.float32)
        if have.shape != want.shape:
            raise ValueError(f"{what}: got the shape {have.shape} instead of {want.shape}")
        cases += 1
        values += want.size
        same += int((have.view(np.uint32) == want.view(np.uint32)).sum())
        furthest = max(furthest, float(np.abs(have.astype(np.float64) - want).max()))

    if args.pooling == "rank":
        if ref.format is None and not ref.whole:
            raise ValueError("The model has no reranking template")
        for query in QUERIES:
            for i, text in enumerate(TEXTS):
                if ref.format is None:
                    tokens = ref.pair(query, text)
                else:
                    # Not one after the other, which would replace what a text contains.
                    before, _, rest = ref.format.partition("{query}")
                    middle, _, after = rest.partition("{document}")
                    tokens = ref.tokens(before + query + middle + text + after)
                if len(tokens) >= args.n_ctx:
                    left_out += 1
                    continue
                reply = ask(args.url, "/rerank", {"query": query, "documents": [text]})
                compare(f"{query!r} {i}", ref.states(tokens)[-1][:1], [reply["results"][0]["relevance_score"]])
    else:
        for text in TEXTS:
            tokens = ref.tokens(text)
            if len(tokens) >= args.n_ctx:
                left_out += 1
                continue
            want = ref.states(tokens)
            reply = ask(args.url, "/embeddings", {"input": tokens, "embd_normalize": -1})
            compare(repr(text[:20]), want if args.pooling == "none" else want[-1:], reply[0]["embedding"])
    passed = same == values and cases > 0
    print(json.dumps({"passed": passed, "cases": cases, "too_long": left_out, "values": values, "identical": same, "max_abs_diff": furthest}))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
