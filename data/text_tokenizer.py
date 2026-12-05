"""BPE over our own captions, as in G-Weird: lowercase, NFC, trained from scratch, nothing downloaded."""

from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers


def train(texts, vocab_size=8192, out="text.json"):
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.normalizer = normalizers.Sequence([normalizers.NFC(), normalizers.Lowercase()])
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=["<unk>"], show_progress=False)
    tok.train_from_iterator(texts, trainer)
    tok.save(out)
    return tok


def load(path):
    return Tokenizer.from_file(path)


def encode(tok, text, length, offset):
    ids = [i + offset for i in tok.encode(text).ids[:length]]
    return ids + [0] * (length - len(ids))
