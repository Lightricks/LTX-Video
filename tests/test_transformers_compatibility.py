import json
from types import SimpleNamespace

import sentencepiece
import torch
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    CLIPImageProcessor,
    Florence2Processor,
    PreTrainedTokenizerFast,
    T5Config,
    T5EncoderModel,
    T5Tokenizer,
)

from ltx_video.utils.prompt_enhance_utils import _generate_image_captions


def test_caption_generation_accepts_native_florence_processor():
    backend = Tokenizer(
        WordLevel(
            {
                "<s>": 0,
                "<pad>": 1,
                "</s>": 2,
                "<unk>": 3,
                "<image>": 4,
                "a": 5,
                "test": 6,
                "caption": 7,
            },
            unk_token="<unk>",
        )
    )
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
        extra_special_tokens={"image_token": "<image>"},
    )
    processor = Florence2Processor(
        image_processor=CLIPImageProcessor(
            image_seq_length=5, do_resize=False, do_center_crop=False
        ),
        tokenizer=tokenizer,
    )
    model = SimpleNamespace(
        device=torch.device("cpu"),
        generate=lambda **kwargs: torch.tensor([[5, 6, 7]]),
    )

    captions = _generate_image_captions(model, processor, [Image.new("RGB", (8, 8))])

    assert captions == ["a test caption"]


def test_t5_loads_sentencepiece_tokenizer_and_local_encoder(tmp_path):
    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text("A cat sitting on a windowsill.\n" * 10)
    sentencepiece.SentencePieceTrainer.train(
        input=str(corpus_path),
        model_prefix=str(tmp_path / "spiece"),
        vocab_size=32,
        hard_vocab_limit=False,
        pad_id=0,
        eos_id=1,
        unk_id=2,
        bos_id=-1,
    )
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "T5Tokenizer", "extra_ids": 0})
    )
    tokenizer = T5Tokenizer.from_pretrained(tmp_path)
    config = T5Config(
        vocab_size=len(tokenizer),
        d_model=16,
        d_ff=32,
        d_kv=4,
        num_heads=4,
        num_layers=1,
        dropout_rate=0.0,
    )
    T5EncoderModel(config).save_pretrained(tmp_path / "text_encoder")
    model = T5EncoderModel.from_pretrained(tmp_path, subfolder="text_encoder")
    inputs = tokenizer("A cat", return_tensors="pt")

    with torch.inference_mode():
        embeddings = model(**inputs).last_hidden_state

    assert embeddings.shape == (*inputs.input_ids.shape, config.d_model)
    assert torch.isfinite(embeddings).all()
