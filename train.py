import time
import numpy as np
from matplotlib import pyplot as plt
from word2vec import Word2Vec, Vocabulary, NegativeSamplingTable


def load_wikitext2(path: str, min_cnt: int = 5) -> list[list[str]]:
    sentences = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('='): # no headers
                continue
            tokens = line.lower().split()
            if tokens:
                sentences.append(tokens)
    freq: dict[str, int] = {}
    for sentence in sentences:
        for word in sentence:
            freq[word] = freq.get(word, 0) + 1
    sentences = [[w if freq[w] >= min_cnt else '<UNK>' for w in s] for s in sentences]
    return sentences


def plot_loss_curve(
    history: list[float],
    window: int = 250,
    filename: str = "loss_curve.png",
) -> None:
    smooth = np.convolve(history, np.ones(window)/window, mode='valid')
    plt.figure(figsize=(8, 5))
    plt.plot(smooth)
    plt.xlabel('training step')
    plt.ylabel('loss')
    plt.title('Smoothed loss curve')
    plt.savefig(filename)
    plt.close()


def print_nearest_neighbors(
    model: Word2Vec,
    vocab: Vocabulary,
    words: list[str] | None = None,
) -> None:
    if words is None:
        words = ["queen", "computer", "dinner"]
    emb_matrix = model.W_in
    norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True) + 1e-8
    emb_norm = emb_matrix / norms
    for w in words:
        if w not in vocab:
            continue
        idx = vocab[w]
        q = emb_norm[idx]
        scores = emb_norm @ q
        scores[idx] = -1
        top_5 = [vocab.idx2word[i] for i in np.argsort(scores)[-5:][::-1]]
        print(f"Closest to {w}: {', '.join(top_5)}\n")


def train(
    corpus_path: str = "wiki.train.txt",
    *,
    min_cnt: int = 5,
    max_sentences: int | None = 3000,
    embed_dim: int = 30,
    epochs: int = 5,
    lr: float = 0.025,
    neg_k: int = 5,
    window: int = 5,
    seed: int = 42,
    eval_words: list[str] | None = None,
) -> tuple[Word2Vec, list[float]]:
    start_time = time.time()
    print("Loading data...")
    corpus = load_wikitext2(corpus_path, min_cnt=min_cnt)
    if max_sentences is not None:
        corpus = corpus[:max_sentences]
    print(f"Loaded {len(corpus)} sentences")
    vocab = Vocabulary(corpus)
    print(f"Vocabulary size: {len(vocab)}")
    table = NegativeSamplingTable(vocab, power=0.75)
    print("Creating model...")
    model = Word2Vec(vocab_size=len(vocab), embed_dim=embed_dim, seed=seed)
    print("Training model...\n")
    all_hist: list[float] = []
    for epoch in range(epochs):
        history = model.train(
            corpus,
            vocab,
            table,
            epochs=1,
            lr=lr,
            neg_k=neg_k,
            window=window,
        )
        all_hist.extend(history)
        avg = np.mean(history)
        print(f"Epoch {epoch+1} loss: {avg:.4f}")
        print_nearest_neighbors(model, vocab, words=eval_words)

    safe_lr = str(lr).replace(".", "p")
    loss_filename = (
        f"loss_curve_"
        f"emb{embed_dim}_ep{epochs}_lr{safe_lr}_neg{neg_k}_win{window}.png"
    )
    plot_loss_curve(all_hist, filename=loss_filename)
    total_time = time.time() - start_time
    print(
        f"Done in {total_time/60:.2f} minutes. "
        f"Loss curve saved to {loss_filename}"
    )
    return model, all_hist


if __name__ == "__main__":
    train()
