# Test results: lr3e-3-wd02

- checkpoint epoch 20, 8976 test games
- loss 2.7017, perplexity 14.9
- top-1 32.00%, top-3 53.57%
- legal moves only: top-1 34.36%, top-3 57.87%
- before filtering, the top-1 guess was illegal in 10.25% of positions

## 3 random examples: top-1 correct

- test game 466, move 23 (Black to play)
  - FEN: `6k1/1p1R3p/p3bpp1/4p3/1P2P3/P4P2/4B1PP/6K1 b - - 0 23`
  - board: https://lichess.org/analysis/6k1/1p1R3p/p3bpp1/4p3/1P2P3/P4P2/4B1PP/6K1_b_-_-_0_23
  - model top 3: e6d7 (79%), g8f7 (12%), g8f8 (2%)
  - actually played: e6d7 (79%)
- test game 214, move 22 (Black to play)
  - FEN: `1r6/r3pp1p/b2p1kp1/4n3/4P3/NB2KP1P/1PP3P1/3R3R b - - 0 22`
  - board: https://lichess.org/analysis/1r6/r3pp1p/b2p1kp1/4n3/4P3/NB2KP1P/1PP3P1/3R3R_b_-_-_0_22
  - model top 3: a7c7 (19%), h7h5 (15%), f6e6 (7%)
  - actually played: a7c7 (19%)
- test game 418, move 24 (Black to play)
  - FEN: `r2k4/pp6/2bRp1n1/5p2/2P5/P1b2NP1/1P3P1P/2K2B1R b - - 0 24`
  - board: https://lichess.org/analysis/r2k4/pp6/2bRp1n1/5p2/2P5/P1b2NP1/1P3P1P/2K2B1R_b_-_-_0_24
  - model top 3: d8e7 (15%), d8c7 (12%), a8c8 (8%)
  - actually played: d8e7 (15%)

## 3 random examples: played move not in top 3

- test game 448, move 27 (Black to play)
  - FEN: `2rr2k1/5p1p/pp4q1/3b4/2P5/1PQR3P/P4PP1/5BK1 b - - 3 27`
  - board: https://lichess.org/analysis/2rr2k1/5p1p/pp4q1/3b4/2P5/1PQR3P/P4PP1/5BK1_b_-_-_3_27
  - model top 3: d5c4 (25%), d5e4 (10%), d5e6 (9%)
  - actually played: g8f8 (1%)
- test game 214, move 39 (White to play)
  - FEN: `8/5p2/2K2k2/2P1p3/4P2p/2PR2rP/8/8 w - - 3 39`
  - board: https://lichess.org/analysis/8/5p2/2K2k2/2P1p3/4P2p/2PR2rP/8/8_w_-_-_3_39
  - model top 3: d3c4 (19%), c3c4 (15%), c6c7 (9%)
  - actually played: c6d7 (9%)
- test game 19, move 23 (White to play)
  - FEN: `r3kn1R/1b3qp1/pn2p1p1/1p1pPpQ1/2pP1PP1/2N5/PPP1B3/2K4R w - - 4 23`
  - board: https://lichess.org/analysis/r3kn1R/1b3qp1/pn2p1p1/1p1pPpQ1/2pP1PP1/2N5/PPP1B3/2K4R_w_-_-_4_23
  - model top 3: h1h7 (13%), e2f3 (9%), f4f5 (8%)
  - actually played: g4f5 (1%)
