"""Persian tokenization and training-only document-frequency/vocabulary fitting."""
from collections import Counter
from dataclasses import dataclass
import re
import unicodedata

PAD, UNK = 0, 1
# A small, explicit portable stopword set, not a copy of Hazm's list.
BASIC_STOPWORDS = frozenset("از به در و با که را این آن برای یا تا بر است بود هست شده شود می هم اما اگر یک".split())
ARABIC_TO_PERSIAN = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ۀ": "ه", "ة": "ه"})


class PersianTokenizer:
    """Choose explicitly between a portable tokenizer and the original Hazm workflow."""

    def __init__(self, backend="basic"):
        self.backend = backend
        if backend == "hazm":
            try:
                from hazm import Normalizer, WordTokenizer, stopwords_list
            except ImportError as exc:
                raise ImportError("Hazm backend requires optional requirements-hazm.txt; "
                                  "or use --tokenizer basic.") from exc
            self.normalizer = Normalizer()
            self.tokenizer = WordTokenizer()
            self.stopwords = set(stopwords_list())
        elif backend == "basic":
            self.stopwords = BASIC_STOPWORDS
        else:
            raise ValueError(f"Unknown tokenizer backend: {backend}")

    def __call__(self, text):
        if not isinstance(text, str):
            raise TypeError("Email text must be a string")
        # Source cleaning removes non-Arabic-block characters before Hazm.
        if self.backend == "hazm":
            cleaned = re.sub(r"[^\u0600-\u06FF\s]", " ", text)
            cleaned = re.sub(r"\s+", " ", cleaned).strip()
            tokens = self.tokenizer.tokenize(self.normalizer.normalize(cleaned))
        else:
            cleaned = unicodedata.normalize("NFKC", text).translate(ARABIC_TO_PERSIAN)
            # Keep letters in the Arabic script; discard punctuation, digits and diacritics.
            cleaned = "".join(ch if "\u0600" <= ch <= "\u06ff" and unicodedata.category(ch).startswith("L")
                              else ("" if unicodedata.category(ch) == "Mn" else " ") for ch in cleaned)
            tokens = cleaned.split()
        return [token for token in tokens if token not in self.stopwords and len(token) > 1]


@dataclass
class Vocabulary:
    token_to_id: dict
    high_document_frequency: set
    min_frequency: int = 2
    max_document_frequency: float = 0.99

    @classmethod
    def fit(cls, train_documents, min_frequency=2, max_document_frequency=0.99):
        """Fit strictly on training documents; validation and test are transform-only."""
        if not train_documents:
            raise ValueError("No training documents")
        if min_frequency < 1 or not 0 < max_document_frequency <= 1:
            raise ValueError("Invalid vocabulary thresholds")
        df = Counter(token for document in train_documents for token in set(document))
        high = {token for token, count in df.items() if count / len(train_documents) > max_document_frequency}
        counts = Counter(token for document in train_documents for token in document if token not in high)
        vocab = {"<PAD>": PAD, "<UNK>": UNK}
        for token in sorted(counts, key=lambda token: (-counts[token], token)):
            if counts[token] >= min_frequency and token not in vocab:
                vocab[token] = len(vocab)
        return cls(vocab, high, min_frequency, max_document_frequency)

    def __len__(self):
        return len(self.token_to_id)

    def encode(self, tokens, max_len):
        if max_len < 1:
            raise ValueError("max_len must be positive")
        ids = [self.token_to_id.get(t, UNK) for t in tokens if t not in self.high_document_frequency][:max_len]
        # An empty document becomes one UNK token so packing is always defined.
        if not ids:
            ids = [UNK]
        length = len(ids)
        return ids + [PAD] * (max_len - length), length

    def to_dict(self):
        return {"token_to_id": self.token_to_id, "high_document_frequency": sorted(self.high_document_frequency),
                "min_frequency": self.min_frequency, "max_document_frequency": self.max_document_frequency}

    @classmethod
    def from_dict(cls, data):
        return cls(dict(data["token_to_id"]), set(data["high_document_frequency"]),
                   data["min_frequency"], data["max_document_frequency"])
