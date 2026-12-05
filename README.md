# Human Chess Move Prediction with a Causal Transformer

CSC413 Final Project - Mateja Cerovina, Sungmin Cho, Tanush Lahir, Abdul Hadi

We train a decoder-only (causal) transformer to predict the next chess move a human player (rated 2100-2299, 10-15 minute rapid games) would make, given the sequence of moves played so far. We compare it against an LSTM baseline using top-1 and top-3 accuracy.

**Contents:** [Repository Structure](#repository-structure) · [Setup](#setup) · [Model](#model) · [Data](#data) · [Training](#training) · [Results](#results) · [Ethical Considerations](#ethical-considerations) · [Authors and Contributions](#authors-and-contributions)

## Repository Structure

```
data/
  raw/            Lichess .pgn.zst archives (not committed)
  processed/      vocabulary and train/val/test token files
src/              data pipeline, models, training, evaluation
notebooks/        colab notebook for training on a GPU
checkpoints/      saved model weights (not committed)
results/
  figures/        architecture figure, training curves, result plots
  metrics/        per-epoch training and validation logs
  test/           test set metrics and example predictions
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Model

<p align="center">
  <img src="results/figures/architecture.png" alt="Architecture" width="600">
</p>

The model is a decoder-only (causal) transformer. It reads the moves played so far as a sequence of Universal Chess Interface (UCI) tokens, such as `e2e4` and `e7e5`. Each token is mapped to a learned 256-dimensional vector, and a learned embedding is added so the model knows the order of the moves.

The vectors go through six transformer blocks, where each block has eight masked self-attention heads and a feed-forward network with a 1,024 unit hidden layer and GELU activation. Both parts normalize their input and have a residual connection. The mask stops a position from seeing later moves. After a final layer normalization, a linear layer outputs scores for 1,899 tokens, including the start and padding tokens.

| Transformer component | Trainable parameters |
| --- | ---: |
| Move and position embeddings | 551,680 |
| Six transformer blocks | 4,738,560 |
| Final layer normalization | 512 |
| Linear output layer | 488,043 |
| **Total** | **5,778,795** |

The LSTM baseline also uses 256-dimensional move embeddings. Its two layers read the moves in order without looking ahead, and a linear layer scores the next move. We used 552 hidden units per layer to give the LSTM **5,766,819 trainable parameters** so it is close to the transformer’s total.

### Test Examples

In test game 466 on move 23, the transformer correctly predicted that Black would move the bishop from e6 to d7 (`e6d7`). It assigned the move 79% probability. In test game 448 on move 27, the transformer gave its highest score to the bishop move `d5c4` with a probability of 25%. Black instead played the king move `g8f8`, which the model gave 1% probability.

## Data

### Source and Format

The model was trained on human chess games from the Lichess open database. The dataset combines standard rated games from October 2016 through March 2017. The data is available in Portable Game Notation (PGN), which is a standard text format for recording chess games. Each game includes the players' ratings, the time control, the result, and the sequence of moves in standard algebraic notation (SAN). [Lichess Open Database](https://database.lichess.org/#standard_games)

### Cleaning and Preprocessing

1. **Filtering.** We kept games where both players had ratings from 2100 to 2299. Requiring both players to fall in this range makes both sides' moves appropriate training targets. We kept games with 10 to 15 minutes of initial time per player and an increment of 0 to 10 seconds per move. We excluded games with missing ratings or time controls and games where either player had a `BOT` title.
2. **Parsing and validating games.** We used `python-chess` to read the PGN main line and replay each move from the standard starting position. We excluded games with parser errors, illegal moves, nonstandard starting positions, no moves, or an invalid result. We also removed duplicate games.
3. **Standardizing moves.** We converted the parsed moves from SAN to Universal Chess Interface (UCI) notation, such as `e2e4` or `a7a8q` for a queen promotion. Each complete UCI move is treated as one token. We kept up to 255 moves per game and reserved one position for the start token.
4. **Splitting the dataset.** We randomly assigned 60% of the games to training, 20% to validation, and 20% to testing, using seed 42 for reproducibility. This gave us 26,928 training games, 8,976 validation games, and 8,976 test games.

### Dataset Analysis

The original archives contain 57,277,181 games. After filtering and removing duplicate games, we retained 44,880 games, or approximately 0.078% of the original dataset. The rating and time-control restrictions account for most of the exclusions.

After truncation, the processed sequences contain 3,425,412 moves. The vocabulary contains 1,897 distinct UCI moves, excluding the start and padding tokens. The 50 most frequent move types account for 27.04% of occurrences, while 126 move types appear fewer than 100 times. The most common move is `g1f3`, which occurs 39,808 times. Promotions occur 7,459 times (0.22% of moves). This uneven distribution suggests that rare moves may be harder to learn.

Across both players in all 44,880 filtered games, the mean Lichess rating is 2175.6 with a standard deviation of 53.8. In total, 67.9% of player appearances are below 2200. The mean absolute rating gap between White and Black is 55.6 points, with a standard deviation of 43.1, so most games are relatively evenly matched.

<p align="center">
  <img src="results/figures/combined_ratings.png" alt="Player ratings" width="49%">
  <img src="results/figures/rating_gap.png" alt="Rating gaps" width="49%">
</p>

The most common time controls were `600+0` (27,796 games, 61.9%), `900+0` (4,087 games, 9.1%), and `600+5` (3,557 games, 7.9%). Most games were played with 10 minutes of initial time per player. This may affect the types of moves played and limits how broadly the results apply to longer time controls.

<p align="center">
  <img src="results/figures/time_control_top5.png" alt="Most common time controls" width="600">
</p>

## Training

![Training and validation loss, and validation top-1 and top-3 accuracy for the final transformer](results/figures/curve_lr3e-3-wd02.png)

We trained with cross-entropy loss and kept the checkpoint with the lowest validation loss. The final transformer used these settings:

| Setting | Value |
| --- | --- |
| Optimizer | AdamW |
| Learning rate | 3e-3 (200 warmup steps, then cosine decay to 0) |
| Weight decay | 0.2 |
| Dropout | 0.1 |
| Batch size | 64 |
| Epochs | 20 |
| Gradient clipping | 1.0 |

We kept the model size fixed and tuned the learning rate, weight decay, dropout, and number of epochs. The final model was chosen by validation loss.

| Learning rate | Weight decay | Dropout | Epochs | Validation loss |
| ---: | ---: | ---: | ---: | ---: |
| 3e-4 | 0.01 | 0 | 20 | 3.485 |
| 3e-4 | 0.01 | 0.1 | 20 | 3.386 |
| 3e-4 | 0.01 | 0.1 | 40 | 3.145 |
| 1e-3 | 0.01 | 0.2 | 20 | 3.068 |
| 1e-3 | 0.01 | 0.1 | 20 | 3.047 |
| 1e-3 | 0.1 | 0.1 | 20 | 2.993 |
| 2e-3 | 0.01 | 0.1 | 20 | 2.947 |
| 2e-3 | 0.1 | 0.1 | 20 | 2.869 |
| 2e-3 | 0.1 | 0.1 | 30 | 2.852 |
| 3e-3 | 0.1 | 0.1 | 20 | 2.798 |
| 2e-3 | 0.2 | 0.1 | 20 | 2.787 |
| **3e-3** | **0.2** | **0.1** | **20** | **2.704** |

For the transformer, raising the learning rate helped the most, and higher weight decay reduced overfitting. Training for 30 epochs instead of 20 helped only a little, so we kept 20.

For the LSTM, we tried learning rates of 1e-3, 2e-3, and 3e-3 with weight decay 0.1, and 3e-3 was the best (validation loss 2.912). At these same three settings, the transformer had a lower validation loss every time (2.993, 2.869, and 2.798, compared with 3.182, 3.005, and 2.912 for the LSTM).

## Results

We evaluated both models on the same 8,976 test games. Top-1 accuracy measures how often the model's first choice matches the played move. Top-3 accuracy counts matches among its first three choices. For the filtered scores, we used `python-chess` to rank only legal moves.

| Model | Unfiltered top-1 | Unfiltered top-3 | Legal-only top-1 | Legal-only top-3 |
| --- | ---: | ---: | ---: | ---: |
| LSTM baseline | 29.28% | 49.92% | 32.11% | 55.26% |
| **Causal transformer** | **32.00%** | **53.57%** | **34.36%** | **57.87%** |

The transformer performed reasonably well given the difficulty of predicting a human decision. Several moves may be reasonable to play at a given position, but our evaluation only counts the one that a human chose. Two players faced with the same board position may choose different moves, so the move history alone may not be enough to predict that choice.

Before filtering, the transformer outperformed the LSTM by 2.72 percentage points in top-1 accuracy and 3.65 points in top-3 accuracy. The transformer ranked the played move first in just under a third of positions and second or third in about one in five positions. For training against a skilled opponent, a short list of likely replies may therefore be more useful than a single prediction.

## Ethical Considerations

One potential misuse is cheating in online chess. Players could use the model to get move suggestions during competitive matches and thus gain an unfair advantage. The intended uses are for training and game review after a match.

We trained and tested the models on Lichess rapid games with 10 to 15 minutes of starting time per player and ratings between 2100 and 2299. A limitation is that the models may be less accurate for players at other skill levels or in blitz and classical games. Additionally, the transformer's first prediction was illegal in 10.25% of test positions before filtering, so for training, the player or system would need to check the legality of suggested moves.

## Authors and Contributions

| Member | Contributions |
|---|---|
| Mateja Cerovina | <ul><li>Dataset statistics and analysis</li><li>Architecture figure</li><li>Final report</li><li>README</li></ul> |
| Sungmin Cho | <ul><li>Model training and hyperparameter tuning</li><li>Training curves</li><li>Architecture figure</li><li>Test-set evaluation</li><li>Legal-move filtering</li></ul> |
| Tanush Lahir | <ul><li>Lichess data preprocessing</li><li>Transformer implementation and testing</li><li>Code cleanup</li><li>Reproducibility checks</li></ul> |
| Abdul Hadi | <ul><li>LSTM and GRU baseline implementation and testing</li><li>LSTM training and learning rate tuning</li><li>LSTM and GRU support in the training script</li><li>Colab training notebook</li><li>Lint fixes</li></ul> |
