# c4_test_megatron

The first 500 documents of `tests/assets/c4_test/data.json`, tokenized with the
test tokenizer (`tests/assets/tokenizer`) into a Megatron `.bin`/`.idx` pair
(`c4_test_text`, uint16 tokens, EOS after each document). Used by the
`gpt_trainstation_debugmodel_megatron` config.

Regenerate with:

```bash
head -500 tests/assets/c4_test/data.json > /tmp/c4_test_500.jsonl
PYTHONPATH=. python scripts/data/megatron_preprocess.py \
  --input /tmp/c4_test_500.jsonl --tokenizer tests/assets/tokenizer \
  --append-eod --output-prefix tests/assets/c4_test_megatron/c4_test
```
