# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import os
import shutil
import tempfile
import unittest

from scripts.download_hf_assets import download_hf_assets
from tokenizers import AddedToken, Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)
from torchtitan.components.tokenizer import BaseTokenizer, HuggingFaceTokenizer


# ChatML (Chat Markup Language) template format.
# See: https://platform.openai.com/docs/guides/text-generation#chat-markup-language-chatml
CHATML_TEMPLATE = (
    "{% for msg in messages %}"
    "<|im_start|>{{ msg.role }}\n{{ msg.content }}<|im_end|>\n"
    "{% endfor %}"
)

SAMPLE_MESSAGES = [
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hi there"},
]

ASSETS_TOKENIZER = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "assets", "tokenizer"
)


class DummyTokenizer(BaseTokenizer):
    """Minimal tokenizer for testing BaseTokenizer-level methods."""

    def __init__(self):
        super().__init__()
        self.eos_id = 2

    def encode(self, text: str, **kwargs) -> list[int]:
        return [ord(c) for c in text]

    def decode(self, token_ids: list[int], **kwargs) -> str:
        return "".join(chr(t) for t in token_ids)

    def get_vocab_size(self) -> int:
        return 256


class TestTokenizerIntegration(unittest.TestCase):
    """Test integration between download_hf_assets and load_tokenizer functions."""

    def setUp(self):
        """Create a temporary directory for test files."""
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Clean up temporary directory."""
        shutil.rmtree(self.temp_dir)

    def test_works_without_tokenizer_config(self):
        """Tokenizer works for encode/decode even without tokenizer_config.json."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Copy only tokenizer.json (no tokenizer_config.json)
            src = os.path.join(ASSETS_TOKENIZER, "tokenizer.json")
            dst = os.path.join(tmpdir, "tokenizer.json")
            shutil.copy2(src, dst)

            with self.assertLogs(level="WARNING") as cm:
                tok = HuggingFaceTokenizer(tokenizer_path=tmpdir)

            # Should have logged a warning
            self.assertTrue(any("tokenizer_config.json" in msg for msg in cm.output))

            # Basic encode/decode should still work
            tokens = tok.encode("hello world")
            self.assertIsInstance(tokens, list)
            self.assertTrue(len(tokens) > 0)

            text = tok.decode(tokens)
            self.assertIsInstance(text, str)
            self.assertIn("hello", text)

            # No chat template should be set
            self.assertIsNone(tok._chat_template)

    def test_same_bos_eos_token_is_inferred_for_both_ids(self):
        """Tokenizers like GPT-2 use one token as both BOS and EOS."""
        with tempfile.TemporaryDirectory() as tmpdir:
            shutil.copy2(
                os.path.join(ASSETS_TOKENIZER, "tokenizer.json"),
                os.path.join(tmpdir, "tokenizer.json"),
            )
            with open(os.path.join(tmpdir, "tokenizer_config.json"), "w") as f:
                json.dump(
                    {
                        "bos_token": "<|end_of_text|>",
                        "eos_token": "<|end_of_text|>",
                    },
                    f,
                )

            tok = HuggingFaceTokenizer(tokenizer_path=tmpdir)

            self.assertIsNotNone(tok.bos_id)
            self.assertEqual(tok.bos_id, tok.eos_id)
            encoded = tok.encode("hello", add_bos=True, add_eos=True)
            self.assertEqual(encoded[0], tok.bos_id)
            self.assertEqual(encoded[-1], tok.eos_id)

    def test_non_special_added_tokens_survive_decoding(self):
        """Loading token metadata must not make ordinary added tokens special."""
        with tempfile.TemporaryDirectory() as tmpdir:
            backend = Tokenizer(
                WordLevel({"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]")
            )
            backend.pre_tokenizer = WhitespaceSplit()
            backend.add_tokens([AddedToken("<domain>", special=False)])
            backend.add_special_tokens([AddedToken("<eos>", special=True)])
            backend.save(os.path.join(tmpdir, "tokenizer.json"))
            with open(os.path.join(tmpdir, "tokenizer_config.json"), "w") as f:
                json.dump(
                    {
                        "eos_token": "<eos>",
                        "added_tokens_decoder": {
                            str(backend.token_to_id(token)): {
                                "content": token,
                                "special": special,
                            }
                            for token, special in (
                                ("<domain>", False),
                                ("<eos>", True),
                            )
                        },
                    },
                    f,
                )

            tok = HuggingFaceTokenizer(tokenizer_path=tmpdir)
            text = "hello <domain> world <eos>"
            token_ids = backend.encode(text).ids
            self.assertEqual(tok.encode(text, add_eos=False), token_ids)
            self.assertEqual(tok.decode(token_ids), "hello <domain> world")
            self.assertEqual(tok.decode(token_ids, skip_special_tokens=False), text)
            added_tokens = tok.tokenizer.get_added_tokens_decoder()
            self.assertFalse(added_tokens[tok.token_to_id("<domain>")].special)
            self.assertTrue(added_tokens[tok.eos_id].special)

    def test_rejects_saved_truncation_and_padding(self):
        path = os.path.join(self.temp_dir, "tokenizer.json")

        def new_backend():
            backend = Tokenizer(WordLevel({"[PAD]": 0, "hello": 1}))
            backend.pre_tokenizer = WhitespaceSplit()
            return backend

        truncated, fixed, multiple, longest = (new_backend() for _ in range(4))
        truncated.enable_truncation(max_length=2)
        fixed.enable_padding(length=2)
        multiple.enable_padding(pad_to_multiple_of=2)
        for backend in (truncated, fixed, multiple):
            backend.save(path)
            with self.assertRaisesRegex(ValueError, "truncate or pad"):
                HuggingFaceTokenizer(tokenizer_path=self.temp_dir)

        longest.enable_padding()
        longest.save(path)
        tok = HuggingFaceTokenizer(tokenizer_path=self.temp_dir)
        self.assertEqual(tok.encode("hello"), [1])

    def _compare_tokenizers(self, our_tokenizer, reference_tokenizer, test_repo_id):
        """
        Comprehensive comparison between our tokenizer and a reference tokenizer.
        Supports both tokenizers library and transformers library tokenizers.

        Args:
            our_tokenizer: Our HuggingFaceTokenizer instance or underlying tokenizer
            reference_tokenizer: Reference tokenizer (tokenizers.Tokenizer or transformers tokenizer)
            test_repo_id: Repository ID for context in error messages
        """
        # Detect tokenizer type and create adapter functions
        is_transformers = hasattr(reference_tokenizer, "vocab_size") and not hasattr(
            reference_tokenizer, "get_vocab_size"
        )

        if is_transformers:
            # Transformers tokenizer API
            def get_vocab_size(tokenizer):
                return len(tokenizer.get_vocab())

            def get_vocab(tokenizer):
                return tokenizer.get_vocab()

            def encode_text(tokenizer, text):
                return tokenizer.encode(text, add_special_tokens=False)

            def decode_tokens(tokenizer, tokens):
                return tokenizer.decode(tokens)

            def get_added_tokens_func(tokenizer):
                # Transformers doesn't have get_added_tokens_decoder, so we'll skip this comparison
                return {}

            tokenizer_type = "transformers"
        else:
            # Tokenizers library API
            def get_vocab_size(tokenizer):
                return len(tokenizer.get_vocab())

            def get_vocab(tokenizer):
                return tokenizer.get_vocab()

            def encode_text(tokenizer, text):
                return tokenizer.encode(text).ids

            def decode_tokens(tokenizer, tokens):
                return tokenizer.decode(tokens)

            def get_added_tokens_func(tokenizer):
                return tokenizer.get_added_tokens_decoder()

            tokenizer_type = "tokenizers"

        # 1. Compare vocabulary sizes
        self.assertEqual(
            our_tokenizer.get_vocab_size(),
            get_vocab_size(reference_tokenizer),
            f"Vocabulary sizes should match for {test_repo_id} ({tokenizer_type})",
        )

        # 2. Compare vocabularies with more comprehensive sampling
        our_vocab = our_tokenizer.get_vocab()
        reference_vocab = get_vocab(reference_tokenizer)

        # Test common tokens
        common_test_tokens = [
            "hello",
            "world",
            "the",
            "and",
            "is",
            "a",
            "to",
            "of",
            "in",
            "for",
        ]
        for token in common_test_tokens:
            if token in our_vocab and token in reference_vocab:
                self.assertEqual(
                    our_vocab[token],
                    reference_vocab[token],
                    f"Token '{token}' should have the same ID in both tokenizers for {test_repo_id} ({tokenizer_type})",
                )

        # Test a random sample of tokens (more comprehensive than just common words)
        import random

        vocab_keys = list(our_vocab.keys())
        if len(vocab_keys) > 50:
            # Sample 50 random tokens for comparison
            sample_tokens = random.sample(vocab_keys, 50)
            for token in sample_tokens:
                if token in reference_vocab:
                    self.assertEqual(
                        our_vocab[token],
                        reference_vocab[token],
                        f"Random sampled token '{token}' should have the same ID in \
both tokenizers for {test_repo_id} ({tokenizer_type})",
                    )

        # 3. Compare special tokens (only for tokenizers library, not transformers)
        if not is_transformers:
            our_added_tokens = our_tokenizer.get_added_tokens_decoder()
            reference_added_tokens = get_added_tokens_func(reference_tokenizer)

            self.assertEqual(
                len(our_added_tokens),
                len(reference_added_tokens),
                f"Number of added special tokens should match for {test_repo_id} ({tokenizer_type})",
            )

            # Compare each added token
            for token_id, our_token in our_added_tokens.items():
                if token_id in reference_added_tokens:
                    reference_token = reference_added_tokens[token_id]
                    self.assertEqual(
                        our_token.content,
                        reference_token.content,
                        f"Special token content should match for ID {token_id} in {test_repo_id} ({tokenizer_type})",
                    )
                    # Compare token properties if they exist
                    if hasattr(our_token, "special") and hasattr(
                        reference_token, "special"
                    ):
                        self.assertEqual(
                            our_token.special,
                            reference_token.special,
                            f"Special token 'special' property should match \
for token '{our_token.content}' in {test_repo_id} ({tokenizer_type})",
                        )

        # 4. Functional testing - encode/decode comparison
        test_texts = [
            "Hello world!",
            "This is a test.",
            "The quick brown fox jumps over the lazy dog.",
            "Special characters: @#$%^&*()",
            "Numbers: 123456789",
            "Mixed: Hello123 World!@#",
            "",  # Empty string
            " ",  # Single space
            "  ",  # Multiple spaces
        ]

        for text in test_texts:
            # Compare encoding - handle different tokenizer types
            if hasattr(our_tokenizer, "tokenizer"):
                # Our wrapper tokenizer - returns list directly
                our_tokens = our_tokenizer.encode(text, add_bos=False, add_eos=False)
            else:
                # Underlying HF tokenizer - returns object with .ids
                our_encoded = our_tokenizer.encode(text)
                our_tokens = (
                    our_encoded.ids if hasattr(our_encoded, "ids") else our_encoded
                )

            reference_tokens = encode_text(reference_tokenizer, text)

            self.assertEqual(
                our_tokens,
                reference_tokens,
                f"Encoded tokens should match for text '{text}' in {test_repo_id} ({tokenizer_type})",
            )

            # Compare decoding:
            # for transformers-Tokenizers, skip_special_tokens=False by default
            # for tokenizers library, skip_special_tokens=True by default
            skip_special_tokens = not is_transformers
            our_decoded = our_tokenizer.decode(
                our_tokens, skip_special_tokens=skip_special_tokens
            )
            reference_decoded = decode_tokens(reference_tokenizer, reference_tokens)

            self.assertEqual(
                our_decoded,
                reference_decoded,
                f"Decoded text should match for '{text}' in {test_repo_id} ({tokenizer_type})",
            )

        # 5. Edge case testing
        edge_cases = [
            "🚀🌟✨",  # Emojis
            "café naïve résumé",  # Accented characters
            "こんにちは世界",  # Non-Latin scripts (Japanese)
            "Здравствуй мир",  # Cyrillic
            "\n\t\r",  # Whitespace characters
            "a" * 1000,  # Very long repeated character
        ]

        for text in edge_cases:
            # Handle different tokenizer types for edge cases too
            if hasattr(our_tokenizer, "tokenizer"):
                our_tokens = our_tokenizer.encode(text, add_bos=False, add_eos=False)
            else:
                our_encoded = our_tokenizer.encode(text)
                our_tokens = (
                    our_encoded.ids if hasattr(our_encoded, "ids") else our_encoded
                )

            reference_tokens = encode_text(reference_tokenizer, text)

            self.assertEqual(
                our_tokens,
                reference_tokens,
                f"Edge case tokens should match for text '{text[:50]}...' in {test_repo_id} ({tokenizer_type})",
            )

    @parametrize(
        "test_repo_id",
        [
            "meta-llama/Llama-3.1-8B",
            "deepseek-ai/DeepSeek-V3",
            # "black-forest-labs/FLUX.1-dev", TODO: load the actual tokenizer
            "Qwen/Qwen2-7B",
        ],
    )
    def test_download_and_build_tokenizer(self, test_repo_id):
        """
        Test downloading tokenizer files and loading them, comparing with official APIs.

        This test:
        1. Downloads tokenizer files using download_hf_tokenizer_files
        2. Loads tokenizer using our load_tokenizer function
        3. Compares behavior with official Tokenizer library
        4. Compares with transformers AutoTokenizer (if available)
        """
        from huggingface_hub.errors import (
            GatedRepoError,
            HfHubHTTPError,
            LocalEntryNotFoundError,
        )

        # Step 1: Download tokenizer files
        try:
            download_hf_assets(
                repo_id=test_repo_id,
                local_dir=self.temp_dir,
                asset_types="tokenizer",
            )
        except (GatedRepoError, HfHubHTTPError, LocalEntryNotFoundError) as e:
            if test_repo_id == "meta-llama/Llama-3.1-8B":
                self.skipTest(
                    f"Could not download tokenizer files for Llama-3.1-8B: {e}"
                )
            else:
                raise e

        # Step 2: Load tokenizer using our function
        model_name = test_repo_id.split("/")[-1]
        tokenizer_dir = "tokenizer" if model_name == "FLUX.1-dev" else "."
        tokenizer_path = os.path.join(self.temp_dir, model_name, tokenizer_dir)
        our_tokenizer = HuggingFaceTokenizer(tokenizer_path=tokenizer_path)

        # Step 3: Load tokenizer using official Tokenizer library (if available)
        official_tokenizer = None
        try:
            official_tokenizer = Tokenizer.from_pretrained(test_repo_id)
        except Exception as e:
            print(f"Warning: Could not load official tokenizer for {test_repo_id}: {e}")

        # Step 4: Load tokenizer using transformers AutoTokenizer (if available)
        transformers_tokenizer = None
        try:
            from transformers import AutoTokenizer

            transformers_tokenizer = AutoTokenizer.from_pretrained(test_repo_id)
        except Exception as e:
            print(f"Warning: Could not load AutoTokenizer for {test_repo_id}: {e}")

        # Step 5: Compare underlying tokenizer attributes (only if official tokenizer is available)
        if official_tokenizer:
            self._compare_tokenizers(
                our_tokenizer.tokenizer, official_tokenizer, test_repo_id
            )

        # Step 6: Compare with transformers tokenizer if available
        if transformers_tokenizer:
            self._compare_tokenizers(
                our_tokenizer, transformers_tokenizer, test_repo_id
            )


class TestBaseTokenizerChatTemplate(unittest.TestCase):
    """Tests for chat template methods on BaseTokenizer."""

    def test_apply_chat_template_renders_chatml(self):
        tok = DummyTokenizer()
        tok.set_chat_template(CHATML_TEMPLATE)
        result = tok.apply_chat_template(SAMPLE_MESSAGES)
        expected = (
            "<|im_start|>user\nHello<|im_end|>\n"
            "<|im_start|>assistant\nHi there<|im_end|>\n"
        )
        self.assertEqual(result, expected)

    def test_apply_chat_template_raises_when_no_template(self):
        tok = DummyTokenizer()
        with self.assertRaises(ValueError):
            tok.apply_chat_template(SAMPLE_MESSAGES)

    def test_raise_exception_available_in_template(self):
        """Models like Llama3.1-Instruct use raise_exception() for input validation.

        Without registering it as a Jinja global, templates that call
        raise_exception() produce a confusing UndefinedError instead of the
        intended TemplateError with a descriptive message.
        """
        from jinja2.exceptions import TemplateError

        tok = DummyTokenizer()
        tok.set_chat_template(
            "{% if messages|length == 0 %}"
            "{{ raise_exception('messages cannot be empty') }}"
            "{% else %}OK{% endif %}"
        )
        self.assertEqual(tok.apply_chat_template(SAMPLE_MESSAGES), "OK")
        with self.assertRaises(TemplateError) as ctx:
            tok.apply_chat_template([])
        self.assertIn("messages cannot be empty", str(ctx.exception))

    def test_tojson_filter(self):
        """Test that tojson filter works in templates."""
        tok = DummyTokenizer()
        tok.set_chat_template("{{ data | tojson(indent=2) }}")
        result = tok.apply_chat_template([], data={"key": "value", "num": 42})
        parsed = json.loads(result)
        self.assertEqual(parsed, {"key": "value", "num": 42})

    def test_loopcontrols_break(self):
        """Test that loop controls (break) work in templates."""
        tok = DummyTokenizer()
        tok.set_chat_template(
            "{% for i in range(10) %}{% if i == 3 %}{% break %}{% endif %}{{ i }}{% endfor %}"
        )
        result = tok.apply_chat_template([])
        self.assertEqual(result, "012")

    def test_strftime_now(self):
        """Test that strftime_now works in templates."""
        from datetime import datetime

        tok = DummyTokenizer()
        tok.set_chat_template("{{ strftime_now('%Y') }}")
        result = tok.apply_chat_template([])
        self.assertEqual(result, str(datetime.now().year))


class TestHuggingFaceChatTemplateAutoLoad(unittest.TestCase):
    """Tests for HuggingFaceTokenizer auto-loading chat_template from config."""

    def test_auto_loads_chat_template_from_config(self):
        """The test asset tokenizer_config.json includes a chat_template field."""
        tok = HuggingFaceTokenizer(tokenizer_path=ASSETS_TOKENIZER)
        self.assertIsNotNone(tok._chat_template)

    def test_no_chat_template_when_config_lacks_field(self):
        """When tokenizer_config.json has no chat_template, _chat_template stays None."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Copy tokenizer files from test assets
            for fname in os.listdir(ASSETS_TOKENIZER):
                src = os.path.join(ASSETS_TOKENIZER, fname)
                dst = os.path.join(tmpdir, fname)
                if os.path.isfile(src):
                    with open(src, "rb") as f_in, open(dst, "wb") as f_out:
                        f_out.write(f_in.read())

            # Remove chat_template from the config
            config_path = os.path.join(tmpdir, "tokenizer_config.json")
            with open(config_path, "r") as f:
                config = json.load(f)
            config.pop("chat_template", None)
            with open(config_path, "w") as f:
                json.dump(config, f)

            tok = HuggingFaceTokenizer(tokenizer_path=tmpdir)
            self.assertIsNone(tok._chat_template)

    def test_auto_loads_chat_template_from_jinja_file(self):
        """Standalone chat_template.jinja is loaded (e.g. GPT-OSS)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            for fname in os.listdir(ASSETS_TOKENIZER):
                src = os.path.join(ASSETS_TOKENIZER, fname)
                dst = os.path.join(tmpdir, fname)
                if os.path.isfile(src):
                    with open(src, "rb") as f_in, open(dst, "wb") as f_out:
                        f_out.write(f_in.read())

            # Remove inline template from config, add standalone .jinja file
            config_path = os.path.join(tmpdir, "tokenizer_config.json")
            with open(config_path, "r") as f:
                config = json.load(f)
            config.pop("chat_template", None)
            with open(config_path, "w") as f:
                json.dump(config, f)
            with open(os.path.join(tmpdir, "chat_template.jinja"), "w") as f:
                f.write(CHATML_TEMPLATE)

            tok = HuggingFaceTokenizer(tokenizer_path=tmpdir)
            self.assertIsNotNone(tok._chat_template)

    def test_jinja_file_takes_priority_over_inline(self):
        """Standalone .jinja file takes priority over inline tokenizer_config.json."""
        with tempfile.TemporaryDirectory() as tmpdir:
            for fname in os.listdir(ASSETS_TOKENIZER):
                src = os.path.join(ASSETS_TOKENIZER, fname)
                dst = os.path.join(tmpdir, fname)
                if os.path.isfile(src):
                    with open(src, "rb") as f_in, open(dst, "wb") as f_out:
                        f_out.write(f_in.read())

            # Config already has inline template; add a different .jinja file
            jinja_template = "{{ messages[0].content }}"
            with open(os.path.join(tmpdir, "chat_template.jinja"), "w") as f:
                f.write(jinja_template)

            tok = HuggingFaceTokenizer(tokenizer_path=tmpdir)
            result = tok.apply_chat_template(SAMPLE_MESSAGES)
            # Should use the .jinja file (just outputs content), not the inline ChatML
            self.assertEqual(result, "Hello")

    def test_renders_generation_tags(self):
        """HF {% generation %} tags (e.g. Qwen3.8, SmolLM3-3B) render as if they were absent."""

        def render(template):
            with tempfile.TemporaryDirectory() as tmpdir:
                shutil.copytree(ASSETS_TOKENIZER, tmpdir, dirs_exist_ok=True)
                with open(os.path.join(tmpdir, "chat_template.jinja"), "w") as f:
                    f.write(template)
                tok = HuggingFaceTokenizer(tokenizer_path=tmpdir)
            return tok.apply_chat_template(SAMPLE_MESSAGES, add_generation_prompt=False)

        tagged = (
            "{% for msg in messages %}<|im_start|>{{ msg.role }}\n"
            "{% if msg.role == 'assistant' %}"
            "{%- generation %}{{ msg.content }}<|im_end|>\n{% endgeneration %}"
            "{% else %}{{ msg.content }}<|im_end|>\n{% endif %}"
            "{% endfor %}"
        )
        untagged = tagged.replace("{%- generation %}", "")
        untagged = untagged.replace("{% endgeneration %}", "")
        expected = (
            "<|im_start|>user\nHello<|im_end|>\n"
            "<|im_start|>assistant\nHi there<|im_end|>\n"
        )
        self.assertEqual(render(tagged), expected)
        self.assertEqual(render(untagged), expected)


instantiate_parametrized_tests(TestTokenizerIntegration)

if __name__ == "__main__":
    unittest.main()
