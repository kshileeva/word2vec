import numpy as np


def softmax(x: np.ndarray) -> np.ndarray:
    original_shape: int | tuple[int, ...] = x.shape
    if len(x.shape) > 1:
        # matrix
        tmp = np.max(x, axis=1)
        x = x - tmp.reshape(x.shape[0], 1)
        x = np.exp(x)
        x /= np.sum(x, axis=1).reshape(x.shape[0], 1)
    else:
        # vector
        x = x - np.max(x)
        x = np.exp(x)
        x /= np.sum(x)
    assert x.shape == original_shape
    return x


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class Vocabulary:

    def __init__(self, corpus: list[list[str]]):
        self.word2idx: dict[str, int] = {}
        self.idx2word: list[str] = []
        self.freq: dict[str, int] = {}

        for sentence in corpus:
            for word in sentence:
                if word not in self.word2idx:
                    idx = len(self.idx2word)
                    self.word2idx[word] = idx
                    self.idx2word.append(word)
                    self.freq[word] = 1
                else:
                    self.freq[word] += 1

        self.unk_token = "<UNK>"
        if self.unk_token not in self.word2idx:
            self.word2idx[self.unk_token] = len(self.idx2word)
            self.idx2word.append(self.unk_token)
            self.freq[self.unk_token] = 1

    def __len__(self) -> int:
        return len(self.word2idx)

    def __contains__(self, word: str) -> bool:
        return word in self.word2idx

    def __getitem__(self, word: str) -> int:
        return self.word2idx.get(word, self.word2idx[self.unk_token])

    def get(self, word: str, default: str | None = None) -> int | str:
        return self.word2idx.get(word, default)

class NegativeSamplingTable:
    TABLE_SIZE = int(1e6)

    def __init__(self, vocab: Vocabulary, power = 0.75):
        freqs = np.array([vocab.freq[vocab.idx2word[i]] for i in range(len(vocab))])
        freqs = freqs ** power
        freqs = freqs / np.sum(freqs)
        cumulative = np.cumsum(freqs)
        uniform = (np.arange(self.TABLE_SIZE) + 0.5) / self.TABLE_SIZE
        self.table = np.searchsorted(cumulative, uniform).astype(np.int32)
    
    def sample(self, k: int) -> np.ndarray:
        indices = np.random.randint(0, self.TABLE_SIZE, size=k)
        return self.table[indices]


def skipgram_loss_and_grad(center_vec: np.ndarray, outside_idx: int, 
                           neg_sample_idxs: list[int], 
                           outside_vecs: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    # loss: -log σ(u_o · v_c) - Σ_k log σ(-u_k · v_c)
    # Gradients are derived from this by applying the chain rule
    u_o = outside_vecs[outside_idx]
    score_pos = sigmoid(np.dot(u_o, center_vec))
    loss_pos = -np.log(score_pos)
    grad_u_o = (score_pos - 1) * center_vec
    grad_center = (score_pos - 1) * u_o

    grad_outside_vecs = np.zeros_like(outside_vecs)
    loss_neg = 0.0
    for neg_sample_idx in neg_sample_idxs:
        u_k = outside_vecs[neg_sample_idx]
        score_neg = sigmoid(np.dot(u_k, center_vec))
        loss_neg += -np.log(1 -score_neg)
        grad_outside_vecs[neg_sample_idx] += score_neg * center_vec
        grad_center += score_neg * u_k
    grad_outside_vecs[outside_idx] += grad_u_o
    return loss_pos + loss_neg, grad_center, grad_outside_vecs
        

def sgd(params: np.ndarray, grads: np.ndarray, lr: float) -> np.ndarray:
    return params - grads * lr

class Word2Vec:

    def __init__(self, vocab_size: int, embed_dim: int, seed: int | None = None):
        if seed is not None:
            np.random.seed(seed)
        self.W_in = (np.random.rand(vocab_size, embed_dim) - 0.5) / embed_dim
        self.W_out = np.zeros((vocab_size, embed_dim))
       
    def forward(self, center_idx: int, outside_idx: int, 
                neg_sample_idxs: list[int]) -> tuple[float, np.ndarray, np.ndarray]:
        center_vec = self.W_in[center_idx]
        return skipgram_loss_and_grad(center_vec, outside_idx, neg_sample_idxs, self.W_out)
    
    def train(self, corpus: list[list[str]], vocab: Vocabulary, 
              table: NegativeSamplingTable, epochs: int, lr: float, 
              neg_k: int, window: int) -> list[float]:
        loss_history = []
        for _ in range(epochs):
            for sentence in corpus:
                for center_position, center_word in enumerate(sentence):
                    center_idx = vocab[center_word]
                    context = np.random.randint(1, window + 1)
                    start: int = max(0, center_position - context)
                    end: int = min(len(sentence), center_position + context + 1)
                    for outside_position in range(start, end):
                        if center_position == outside_position:
                            continue
                        outside_idx = vocab[sentence[outside_position]]
                        neg_sample_idxs = table.sample(neg_k)
                        loss, grad_in, grad_out = self.forward(center_idx, outside_idx, neg_sample_idxs)
                        loss_history.append(loss)

                        # sparse update on rows
                        self.W_in[center_idx] -= grad_in * lr
                        self.W_out[outside_idx] -= grad_out[outside_idx] * lr
                        for neg_sample in neg_sample_idxs:
                            self.W_out[neg_sample] -= grad_out[neg_sample] * lr
        return loss_history
    
    def get_embedding(self, idx: int) -> np.ndarray:
        return self.W_in[idx]
