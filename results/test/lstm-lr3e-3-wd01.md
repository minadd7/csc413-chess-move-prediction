# Test results: lstm-lr3e-3-wd01

- checkpoint epoch 16, 8976 test games
- loss 2.9124, perplexity 18.4
- top-1 29.28%, top-3 49.92%
- legal moves only: top-1 32.11%, top-3 55.26%
- before filtering, the top-1 guess was illegal in 12.84% of positions

## 3 random examples: top-1 correct

- test game 257, move 46 (White to play)
  - FEN: `8/7p/1K4p1/4k3/1p6/1P4PP/8/8 w - - 0 46`
  - board: https://lichess.org/analysis/8/7p/1K4p1/4k3/1p6/1P4PP/8/8_w_-_-_0_46
  - model top 3: b6c5 (21%), b3b4 (19%), b6c6 (9%)
  - actually played: b6c5 (21%)
- test game 499, move 27 (White to play)
  - FEN: `r3k2r/2p1bp2/3p4/5N2/1pP2P2/4B1P1/PP4pK/R7 w kq - 0 27`
  - board: https://lichess.org/analysis/r3k2r/2p1bp2/3p4/5N2/1pP2P2/4B1P1/PP4pK/R7_w_kq_-_0_27
  - model top 3: h2g2 (40%), h1g2 (26%), h2h1 (6%)
  - actually played: h2g2 (40%)
- test game 282, move 43 (Black to play)
  - FEN: `4r1k1/3P2pp/R7/P2n1p2/1P2p3/6P1/6K1/6B1 b - - 0 43`
  - board: https://lichess.org/analysis/4r1k1/3P2pp/R7/P2n1p2/1P2p3/6P1/6K1/6B1_b_-_-_0_43
  - model top 3: e8d8 (14%), e4e3 (10%), g7g6 (7%)
  - actually played: e8d8 (14%)

## 3 random examples: played move not in top 3

- test game 39, move 23 (Black to play)
  - FEN: `2rq2k1/pp3rbp/2b2pp1/1B1pp3/1B6/5N2/PP2QPPP/2RR2K1 b - - 5 23`
  - board: https://lichess.org/analysis/2rq2k1/pp3rbp/2b2pp1/1B1pp3/1B6/5N2/PP2QPPP/2RR2K1_b_-_-_5_23
  - model top 3: d8e7 (16%), d8b6 (15%), e5e4 (13%)
  - actually played: f7c7 (0%)
- test game 245, move 22 (White to play)
  - FEN: `r5k1/p4ppp/2p5/q2p2Q1/3p4/2P2P2/PP4PP/4R1K1 w - - 0 22`
  - board: https://lichess.org/analysis/r5k1/p4ppp/2p5/q2p2Q1/3p4/2P2P2/PP4PP/4R1K1_w_-_-_0_22
  - model top 3: e1e7 (16%), c3d4 (14%), e1e8 (12%)
  - actually played: g5e5 (0%)
- test game 472, move 19 (White to play)
  - FEN: `4rrk1/ppp3pp/2n2p2/4p3/6N1/3P4/PPP3KP/R1B2R2 w - - 0 19`
  - board: https://lichess.org/analysis/4rrk1/ppp3pp/2n2p2/4p3/6N1/3P4/PPP3KP/R1B2R2_w_-_-_0_19
  - model top 3: g4f6 (20%), c2c3 (12%), g4h6 (7%)
  - actually played: c1e3 (5%)
