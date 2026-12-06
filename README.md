# ML-Final-Project

The goal of this project is to predict a player's League of Legends rank from their match performance. We wanted to compare a k-nearest neighbors (k-NN) classifier implemented with NumPy against a neural network using scikit-learn. Both notebooks use the same features and train/validation/test split so their results can be compared directly.

## Approach

1. We join match statistics, summoner-match recods, match details, and rank labels from four CSV tables and only keep ranked 'CLASSIC' games with a valid duration
2. Aggregate games by player while keeping players with at leaste 5 games. Features include average kills, deaths, assitsts, minions, gold, damage dealt damage taken, vision kills per minute, and win rate.
3. Predict one of ten rank tiers (Iron through Challenger). Split players into 70% training, 15% validation, and 15% test sets. We then fit the feature scaler on the training set only.
4. Select the k-NN neighbor count using validation accuracy, and train a two-hidden-layer neural network. We then evaluate each on the test set with exact rank accruacy.

## Results
The notebook outputs report these results:
