### Fixed-key Training

## Small Dataset
python3 main.py preprocess --small-dataset

# SeparateNetworksModel
python3 main.py train --model-type SeparateNetworksModel
python3 main.py evaluate
python3 main.py analyze

# MultiHeadModel
python3 main.py train --model-type MultiHeadModel
python3 main.py evaluate
python3 main.py analyze

## Large Dataset
python3 main.py preprocess

# SeparateNetworksModel
python3 main.py train --model-type SeparateNetworksModel
python3 main.py evaluate
python3 main.py analyze

# MultiHeadModel
python3 main.py train --model-type MultiHeadModel
python3 main.py evaluate
python3 main.py analyze

### Variable-key Training
python3 main.py preprocess --variable-key

# SeparateNetworksModel
python3 main.py train --variable-key --model-type SeparateNetworksModel
python3 main.py evaluate --variable-key
python3 main.py analyze --variable-key

# MultiHeadModel
python3 main.py train --variable-key --model-type MultiHeadModel
python3 main.py evaluate --variable-key
python3 main.py analyze --variable-key