# Word2Vec with NumPy

Implementation of Skip-Gram with Negative Sampling in pure NumPy

## Files

```
word2vec.py          # core implementation
test_word2vec.py     # TDD pytest suite
train.py             # preprocessing, training loop, evaluation
wiki.train.txt       # corpus
```

## Algorithm

For each center word `v_c` and positive context word `u_o`, minimise:

```
J = -log σ(u_o · v_c) - Σ_k log σ(-u_k · v_c)
```

`u_k` are K words sampled from the noise distribution, replacing the full-vocabulary softmax with K+1 binary sigmoid classifications.

| Component | Role |
|---|---|
| `sigmoid` | scores each (center, context) pair |
| `Vocabulary` | word <-> index mapping, frequency counts, UNK |
| `NegativeSamplingTable` | samples noise words proportional to `freq^0.75` |
| `skipgram_loss_and_grad` | forward pass + gradients |
| `sgd` | sparse row updates on `W_in`, `W_out` |

## Running

**Install dependencies:**
```bash
pip install numpy matplotlib pytest
```

**Run tests:**
```bash
pytest test_word2vec.py -v
```

**Data downloaded from:**
```bash
wget https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt -O wiki.train.txt
```

**Train:**
```bash
python train.py
```


## Results

Trained on 3000 sentences from WikiText-2: `vocab= 14,227`, `embed_dim=30`, 5 epochs,
`lr=0.025`, `neg_k=5`, `window=5`. Total training time: ~50 minutes on standard laptop CPU.

| Epoch | Loss | Closest to `queen` | Closest to `computer` | Closest to `dinner` |
|---|---|---|---|---|
| 1 | 2.5337 | actress, savannah, aerodromes | offer, indeed, serious | interpreted, alphabet, noam |
| 2 | 2.2489 | dad, roy, funerary | safe, hoped, slow | wood, iris, cuba |
| 3 | 2.1772 | roy, dad, segontium | slow, desirable, safe | transports, chomsky, denver |
| 4 | 2.1320 | roy, abraham, subhash | seemed, analyzed, desirable | mp, hitler, serpents |
| 5 | 2.0992 | walter, nancy, roy | analyzed, desirable, enduring | mp, soloist, cyclones |

Loss decreases consistently across all epochs confirming the optimisation is correct.


## Limitations and possible extensions

- **Speed**: the training loop is pure Python. Next step would be vectorising
  across the context window
- **Corpus size**: WikiText-2 is too small for high-quality embeddings
- **Single embedding**: only `W_in` is used as the final embedding; averaging
  `W_in` and `W_out` sometimes improves quality
- **No learning rate decay**: the original paper decays lr linearly to near zero;
  a fixed lr underperforms
- **Unigram distribution = 3/4 is empirical**: the noise distribution exponent was chosen by Mikolov et al. (2013) experimentally
- **Threshold for rare words**: words appearing fewer than 5 times have
insufficient co-occurrence statistics for meaningful embeddings. Keeping them
wastes embedding matrix rows and pollutes the sampling table. They are replaced
with <UNK> before vocabulary construction

## References

- Mikolov et al. (2013) — *Distributed Representations of Words and Phrases and
  their Compositionality*
- CS224N Assignment 2 (2023), Stanford NLP Group
