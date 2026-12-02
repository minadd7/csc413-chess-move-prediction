# Test results: lr3e-3-wd01

- checkpoint epoch 20, 8976 test games
- loss 2.7921, perplexity 16.3
- top-1 31.24%, top-3 52.44%
- legal moves only: top-1 33.76%, top-3 57.05%
- before filtering, the top-1 guess was illegal in 11.27% of positions

## 3 random examples: top-1 correct

- test game 495, move 14 (White to play)
  - FEN: `2b1kb1r/2pp1ppp/1np5/4P3/1qP5/1P4P1/4QP1P/BN2KB1R w Kk - 1 14`
  - board: https://lichess.org/analysis/2b1kb1r/2pp1ppp/1np5/4P3/1qP5/1P4P1/4QP1P/BN2KB1R_w_Kk_-_1_14
  - model top 3: b1d2 (46%), a1c3 (22%), e2d2 (16%)
  - actually played: b1d2 (46%)
- test game 229, move 20 (White to play)
  - FEN: `1rbq1rn1/p1p2p1k/3b3p/4pN2/2ppP3/1P1P2NP/P1PBQP2/2KR3R w - - 0 20`
  - board: https://lichess.org/analysis/1rbq1rn1/p1p2p1k/3b3p/4pN2/2ppP3/1P1P2NP/P1PBQP2/2KR3R_w_-_-_0_20
  - model top 3: d3c4 (36%), b3c4 (22%), f2f4 (6%)
  - actually played: d3c4 (36%)
- test game 438, move 33 (Black to play)
  - FEN: `5r2/1P1Qnpkp/4p1p1/1r2q3/3p4/1P3B1P/5PP1/1RR3K1 b - - 6 33`
  - board: https://lichess.org/analysis/5r2/1P1Qnpkp/4p1p1/1r2q3/3p4/1P3B1P/5PP1/1RR3K1_b_-_-_6_33
  - model top 3: e7f5 (21%), e7d5 (18%), f8a8 (6%)
  - actually played: e7f5 (21%)

## 3 random examples: played move not in top 3

- test game 409, move 17 (Black to play)
  - FEN: `r1bk2r1/p7/2p3Bp/n1bq1p1Q/4p3/2P5/PP1P1PPP/RNB2RK1 b - - 2 17`
  - board: https://lichess.org/analysis/r1bk2r1/p7/2p3Bp/n1bq1p1Q/4p3/2P5/PP1P1PPP/RNB2RK1_b_-_-_2_17
  - model top 3: g8g7 (32%), a5b7 (4%), g8g5 (4%)
  - actually played: c8e6 (3%)
- test game 41, move 51 (White to play)
  - FEN: `8/7p/6k1/4Q1p1/8/3p2PP/4bP2/6K1 w - - 3 51`
  - board: https://lichess.org/analysis/8/7p/6k1/4Q1p1/8/3p2PP/4bP2/6K1_w_-_-_3_51
  - model top 3: e5e8 (26%), e5e6 (19%), g1g2 (13%)
  - actually played: f2f4 (1%)
- test game 260, move 35 (Black to play)
  - FEN: `1n6/p7/2pk3p/5B2/P1bP1PP1/5P2/5K2/8 b - - 0 35`
  - board: https://lichess.org/analysis/1n6/p7/2pk3p/5B2/P1bP1PP1/5P2/5K2/8_b_-_-_0_35
  - model top 3: f5g4 (15%), c4d5 (10%), c4c3 (10%)
  - actually played: b8d7 (9%)
