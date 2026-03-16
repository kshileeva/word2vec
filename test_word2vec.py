# run with  `pytest test_word2vec.py -v`
import numpy as np
import pytest

try:
    from word2vec import (
        softmax,
        sigmoid,
        Vocabulary,
        NegativeSamplingTable,
        skipgram_loss_and_grad,
        sgd,
        Word2Vec,
    )
    MODULE_AVAILABLE = True
except ImportError:
    MODULE_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not MODULE_AVAILABLE, reason="word2vec.py not implemented yet"
)


TINY_CORPUS = [
    ["this", "task", "is", "quite", "fun"],
    ["the", "brain", "is", "in", "flight", "mode"],
    ["no", "train", "means", "there", "is", "no", "practical", "gain"],
]

@pytest.fixture
def vocab():
    return Vocabulary(TINY_CORPUS)

@pytest.fixture
def sample_table(vocab):
    return NegativeSamplingTable(vocab, power=0.75)

@pytest.fixture(params=[5, 10, 50])
def embed_dim(request):
    return request.param

@pytest.fixture
def model(vocab, embed_dim):
    np.random.seed(42)
    return Word2Vec(vocab_size=len(vocab), embed_dim=embed_dim)


class TestSoftmax:
    def test_output_sums_to_one(self):
        x = np.array([1.0, 2.0, 3.0, 4.0])
        assert np.isclose(softmax(x).sum(), 1.0)

    def test_output_values_in_zero_one(self):
        x = np.random.randn(100)
        result = softmax(x)
        assert np.all(result >= 0) and np.all(result <= 1)

    def test_largest_input_gets_largest_probability(self):
        x = np.array([1.0, 5.0, 2.0])
        result = softmax(x)
        assert np.argmax(result) == 1

    def test_numerical_stability_large_values(self):
        """softmax must not overflow for large inputs (subtract max trick)."""
        x = np.array([1000.0, 1001.0, 1002.0])
        result = softmax(x)
        assert np.all(np.isfinite(result))
        assert np.isclose(result.sum(), 1.0)

    def test_numerical_stability_negative_values(self):
        x = np.array([-1000.0, -999.0, -998.0])
        result = softmax(x)
        assert np.all(np.isfinite(result))
        assert np.isclose(result.sum(), 1.0)

    def test_output_shape_preserved(self):
        x = np.random.randn(7)
        assert softmax(x).shape == (7,)

    def test_uniform_input_gives_uniform_output(self):
        x = np.ones(5)
        result = softmax(x)
        assert np.allclose(result, np.full(5, 0.2))


class TestSigmoid:
    def test_output_range(self):
        x = np.linspace(-10, 10, 200)
        result = sigmoid(x)
        assert np.all(result > 0) and np.all(result < 1)

    def test_zero_maps_to_half(self):
        assert np.isclose(sigmoid(0.0), 0.5)

    def test_symmetry(self):
        """σ(-x) == 1 - σ(x) for all x"""
        x = np.array([0.5, 1.0, 2.5, -3.0])
        assert np.allclose(sigmoid(-x), 1 - sigmoid(x))

    def test_large_positive_approaches_one(self):
        assert sigmoid(500.0) > 0.9999

    def test_large_negative_approaches_zero(self):
        assert sigmoid(-500.0) < 1e-4

    def test_vectorised(self):
        x = np.array([-1.0, 0.0, 1.0])
        result = sigmoid(x)
        assert result.shape == (3,)
        assert np.allclose(result, [sigmoid(-1.0), 0.5, sigmoid(1.0)])


class TestVocabulary:
    def test_contains_all_unique_words(self, vocab):
        flat = {w for sent in TINY_CORPUS for w in sent}
        for word in flat:
            assert word in vocab

    def test_word_to_index_is_integer(self, vocab):
        assert isinstance(vocab["this"], int)

    def test_index_to_word_round_trip(self, vocab):
        for word in ["this", "task", "the"]:
            idx = vocab[word]
            assert vocab.idx2word[idx] == word

    def test_no_duplicate_indices(self, vocab):
        indices = [vocab[w] for w in vocab.word2idx]
        assert len(indices) == len(set(indices))

    def test_length_equals_unique_words(self, vocab):
        flat = {w for sent in TINY_CORPUS for w in sent}
        assert len(vocab) == len(flat) + 1  # +1 for UNK

    def test_unk_token_present(self, vocab):
        assert vocab.unk_token in vocab

    def test_unk_returned_for_unseen_word(self, vocab):
        unk_idx = vocab[vocab.unk_token]
        assert vocab.get("thisworddoesnotexist_xyz", vocab.unk_token) == vocab.unk_token or \
               vocab["thisworddoesnotexist_xyz"] == unk_idx  # either API is fine

    def test_word_frequencies_positive(self, vocab):
        for word in vocab.word2idx:
            assert vocab.freq[word] >= 1

    def test_the_is_most_frequent(self, vocab):
        max_freq_word = max(vocab.freq, key=vocab.freq.get)
        assert max_freq_word == "is"


class TestNegativeSamplingTable:
    def test_returns_integer_index(self, sample_table):
        idx = sample_table.sample(1)
        assert np.issubdtype(type(idx[0]), np.integer) or isinstance(idx[0], int)

    def test_sample_k_returns_k_items(self, sample_table):
        samples = sample_table.sample(5)
        assert len(samples) == 5

    def test_samples_are_valid_vocab_indices(self, vocab, sample_table):
        samples = sample_table.sample(1000)
        assert all(0 <= s < len(vocab) for s in samples)

    def test_high_freq_word_sampled_more_often(self, vocab, sample_table):
        samples = sample_table.sample(10_000)
        the_idx = vocab["is"]
        rare_idx = vocab["train"]
        the_count = np.sum(np.array(samples) == the_idx)
        rare_count = np.sum(np.array(samples) == rare_idx)
        assert the_count > rare_count

    def test_power_075_suppresses_high_freq(self, vocab):
        """
        With raw freq (power=1) 'is' dominates more than with 0.75.
        This confirms the table respects the power parameter
        """
        table_raw = NegativeSamplingTable(vocab, power=1.0)
        table_sqrt = NegativeSamplingTable(vocab, power=0.75)
        the_idx = vocab["is"]
        n = 10_000
        raw_freq = np.mean(np.array(table_raw.sample(n)) == the_idx)
        sqrt_freq = np.mean(np.array(table_sqrt.sample(n)) == the_idx)
        assert raw_freq > sqrt_freq


class TestSkipgramLossAndGrad:
    @pytest.fixture
    def setup(self):
        np.random.seed(0)
        vocab_size, dim = 20, 5
        outside_vecs = np.random.randn(vocab_size, dim) * 0.1
        center_vec = np.random.randn(dim) * 0.1
        outside_idx = 2
        neg_idxs = [5, 7, 11]
        return center_vec, outside_idx, neg_idxs, outside_vecs

    def test_loss_is_scalar(self, setup):
        cv, oi, ni, ov = setup
        loss, _, _ = skipgram_loss_and_grad(cv, oi, ni, ov)
        assert np.isscalar(loss) or loss.shape == ()

    def test_loss_is_non_negative(self, setup):
        cv, oi, ni, ov = setup
        loss, _, _ = skipgram_loss_and_grad(cv, oi, ni, ov)
        assert loss >= 0

    def test_grad_center_shape(self, setup):
        cv, oi, ni, ov = setup
        dim = cv.shape[0]
        _, grad_c, _ = skipgram_loss_and_grad(cv, oi, ni, ov)
        assert grad_c.shape == (dim,)

    def test_grad_outside_vecs_shape(self, setup):
        cv, oi, ni, ov = setup
        vocab_size, dim = ov.shape
        _, _, grad_ov = skipgram_loss_and_grad(cv, oi, ni, ov)
        assert grad_ov.shape == (vocab_size, dim)

    def test_only_positive_and_negative_rows_have_nonzero_grad(self, setup):
        cv, oi, ni, ov = setup
        vocab_size = ov.shape[0]
        _, _, grad_ov = skipgram_loss_and_grad(cv, oi, ni, ov)
        touched = {oi} | set(ni)
        for i in range(vocab_size):
            if i not in touched:
                assert np.allclose(grad_ov[i], 0), (
                    f"Row {i} should have zero gradient but got {grad_ov[i]}"
                )

    def test_gradient_check_center_vec(self, setup):
        """Numerical gradient check for grad_center (finite differences)."""
        cv, oi, ni, ov = setup
        eps = 1e-5

        _, grad_c, _ = skipgram_loss_and_grad(cv, oi, ni, ov)
        num_grad = np.zeros_like(cv)
        for i in range(cv.shape[0]):
            cv_plus = cv.copy()
            cv_plus[i] += eps
            cv_minus = cv.copy()
            cv_minus[i] -= eps
            loss_plus, _, _ = skipgram_loss_and_grad(cv_plus, oi, ni, ov)
            loss_minus, _, _ = skipgram_loss_and_grad(cv_minus, oi, ni, ov)
            num_grad[i] = (loss_plus - loss_minus) / (2 * eps)

        assert np.allclose(grad_c, num_grad, atol=1e-5), (
            f"Analytical grad_center does not match numerical gradient.\n"
            f"Max diff: {np.max(np.abs(grad_c - num_grad)):.2e}"
        )

    def test_gradient_check_outside_vecs(self, setup):
        cv, oi, ni, ov = setup
        eps = 1e-5

        _, _, grad_ov = skipgram_loss_and_grad(cv, oi, ni, ov)
        num_grad = np.zeros_like(ov)

        for i in range(ov.shape[0]):
            for j in range(ov.shape[1]):
                ov_plus = ov.copy()
                ov_plus[i, j] += eps
                ov_minus = ov.copy()
                ov_minus[i, j] -= eps
                loss_plus, _, _ = skipgram_loss_and_grad(cv, oi, ni, ov_plus)
                loss_minus, _, _ = skipgram_loss_and_grad(cv, oi, ni, ov_minus)
                num_grad[i, j] = (loss_plus - loss_minus) / (2 * eps)

        assert np.allclose(grad_ov, num_grad, atol=1e-5), (
            f"Analytical grad_outside_vecs does not match numerical gradient.\n"
            f"Max diff: {np.max(np.abs(grad_ov - num_grad)):.2e}"
        )

    def test_loss_lower_when_vectors_aligned(self):
        D = 8
        V = 10
        np.random.seed(1)

        # aligned: outside[0] == center_vec => high dot product
        cv_aligned = np.ones(D)
        ov_aligned = np.zeros((V, D))
        ov_aligned[0] = np.ones(D)  # positive word perfectly aligned

        # random: low dot product expected
        cv_random = np.random.randn(D) * 0.01
        ov_random = np.random.randn(V, D) * 0.01

        neg_idxs = [3, 5, 7]
        loss_aligned, _, _ = skipgram_loss_and_grad(cv_aligned, 0, neg_idxs, ov_aligned)
        loss_random,  _, _ = skipgram_loss_and_grad(cv_random,  0, neg_idxs, ov_random)

        assert loss_aligned < loss_random


class TestSgd:

    def test_parameters_decrease_in_gradient_direction(self):
        params = np.array([1.0, 2.0, 3.0])
        grads = np.array([0.1, 0.2, 0.3])
        lr = 0.5
        updated = sgd(params.copy(), grads, lr)
        expected = np.array([0.95, 1.9, 2.85])
        assert np.allclose(updated, expected)

    def test_zero_gradient_leaves_params_unchanged(self):
        params = np.array([1.0, 2.0, 3.0])
        grads = np.zeros(3)
        updated = sgd(params.copy(), grads, lr=0.1)
        assert np.allclose(updated, params)

    def test_learning_rate_scales_update(self):
        params = np.ones(4)
        grads = np.ones(4)
        updated_small = sgd(params.copy(), grads, lr=0.01)
        updated_large = sgd(params.copy(), grads, lr=1.0)
        # larger lr => further from original
        assert np.all(np.abs(updated_large - params) > np.abs(updated_small - params))


class TestWord2Vec:
    """
    Word2Vec wraps two embedding matrices:
        W_in  (center word embeddings)   shape (vocab_size, embed_dim)
        W_out (outside word embeddings)  shape (vocab_size, embed_dim)
    """

    def test_embedding_matrices_have_correct_shape(self, model, vocab, embed_dim):
        assert model.W_in.shape == (len(vocab), embed_dim)
        assert model.W_out.shape == (len(vocab), embed_dim)

    def test_forward_returns_loss_and_grads(self, model, vocab):
        center_idx = vocab["this"]
        outside_idx = vocab["is"]
        neg_idxs = [vocab["task"], vocab["quite"], vocab["fun"]]
        result = model.forward(center_idx, outside_idx, neg_idxs)
        assert len(result) == 3  # loss, grad_W_in, grad_W_out

    def test_forward_loss_is_non_negative(self, model, vocab):
        center_idx = vocab["this"]
        outside_idx = vocab["is"]
        neg_idxs = [vocab["task"], vocab["quite"]]
        loss, _, _ = model.forward(center_idx, outside_idx, neg_idxs)
        assert loss >= 0

    def test_loss_decreases_after_many_updates(self, vocab, embed_dim):
        """
        After enough sgd steps on a single (center, outside) pair,
        the loss for that pair must go down
        """
        np.random.seed(7)
        model = Word2Vec(vocab_size=len(vocab), embed_dim=embed_dim)

        center_idx = vocab["this"]
        outside_idx = vocab["is"]
        neg_idxs = [vocab["task"], vocab["quite"], vocab["fun"]]
        lr = 0.1

        loss_initial, _, _ = model.forward(center_idx, outside_idx, neg_idxs)

        for _ in range(200):
            _loss, grad_in, grad_out = model.forward(center_idx, outside_idx, neg_idxs)
            model.W_in = sgd(model.W_in, grad_in, lr)
            model.W_out = sgd(model.W_out, grad_out, lr)

        loss_final, _, _ = model.forward(center_idx, outside_idx, neg_idxs)
        assert loss_final < loss_initial, (
            f"Loss should decrease after training. "
            f"Initial: {loss_initial:.4f}, Final: {loss_final:.4f}"
        )

    def test_different_seeds_give_different_embeddings(self, vocab, embed_dim):
        m1 = Word2Vec(vocab_size=len(vocab), embed_dim=embed_dim, seed=1)
        m2 = Word2Vec(vocab_size=len(vocab), embed_dim=embed_dim, seed=2)
        assert not np.allclose(m1.W_in, m2.W_in)

    def test_get_embedding_returns_correct_row(self, model, vocab):
        idx = vocab["this"]
        embedding = model.get_embedding(idx)
        assert np.allclose(embedding, model.W_in[idx])
        assert embedding.shape == (model.W_in.shape[1],)


class TestTrainingLoop:
    """
    Word2Vec.train(dataset, epochs, lr, neg_k) should run without error
    and reduce average loss over time.

    'dataset': list of tokenized sentences (list[list[str]])
    """

    def test_train_runs_without_error(self, vocab, embed_dim):
        np.random.seed(0)
        model = Word2Vec(vocab_size=len(vocab), embed_dim=embed_dim)
        table = NegativeSamplingTable(vocab, power=0.75)
        # Should complete without raising
        model.train(TINY_CORPUS, vocab, table, epochs=1, lr=0.025, neg_k=5, window=2)

    def test_train_returns_loss_history(self, vocab, embed_dim):
        np.random.seed(0)
        model = Word2Vec(vocab_size=len(vocab), embed_dim=embed_dim)
        table = NegativeSamplingTable(vocab, power=0.75)
        history = model.train(TINY_CORPUS, vocab, table, epochs=2, lr=0.025, neg_k=5, window=2)
        assert history is not None and len(history) > 0

    def test_average_loss_decreases_over_epochs(self, vocab):
        """
        Train for several epochs on a tiny corpus.
        The mean loss in the last epoch must be less than in the first.
        Loss won't necessarily decrease every step
        """
        np.random.seed(42)
        model = Word2Vec(vocab_size=len(vocab), embed_dim=10)
        table = NegativeSamplingTable(vocab, power=0.75)
        history = model.train(
            TINY_CORPUS, vocab, table, epochs=30, lr=0.05, neg_k=3, window=2
        )

        # compare mean loss first epoch vs last epoch
        n = len(history) // 30
        first = np.mean(history[:n])
        last = np.mean(history[-n:])
        assert last < first, (
            f"Expected loss to decrease. First epoch avg: {first:.4f}, "
            f"Last epoch avg: {last:.4f}"
        )
