# MiniGPT Shakespeare

MiniGPT is a 1,827,137-parameter, decoder-only Transformer trained from scratch on Tiny Shakespeare. It learns to predict the next character in a passage and generates dialogue one character at a time. The PyTorch implementation is in [v2.py](v2.py). Download the trained weights from [Pratister/minigpt-shakespeare on Hugging Face](https://huggingface.co/Pratister/minigpt-shakespeare/tree/main).

## Generate text with the trained model

From the project directory, create a Python environment and install PyTorch. The script uses the Apple GPU through MPS when available and falls back to the CPU.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch
```

Download the checkpoint and generate a sample. Loading the checkpoint requires only PyTorch and `v2.py`.

```sh
curl -fL https://huggingface.co/Pratister/minigpt-shakespeare/resolve/main/minigpt.pt -o minigpt.pt
python v2.py --load minigpt.pt
```

Generation starts with a newline. The model reads up to the most recent 128 characters, converts its scores for the next character into probabilities with softmax, and samples one character. It appends the result and repeats until it has generated 500 new characters.

## How the model works

1. **Encode the text.** Each of the 65 distinct characters in [input.txt](input.txt) gets an integer ID, including spaces, punctuation, and newlines. Each ID has a learned 192-dimensional embedding. The model adds a learned position embedding so it can distinguish the order of the characters.
2. **Read the context.** Four Transformer blocks process the embeddings. Each block has four causal self-attention heads, so each position can use the current and earlier characters to make its prediction. A feed-forward network expands the representation from 192 to 768 dimensions, applies ReLU, and projects it back to 192. Both attention and the feed-forward network use layer normalization before the operation and a residual connection around it. Training uses 0.1 dropout.
3. **Predict the next character.** A final layer normalization and linear projection produce 65 scores at each position. During training, the target sequence is shifted forward by one character. For example, an input of `ROME` has targets `OMEO` in the passage `ROMEO`. Cross-entropy loss measures how well the model predicts all four targets from their respective prefixes.

## Train from scratch

With the environment active, run the following from the directory containing `input.txt`. This saves your run separately from the downloaded checkpoint.

```sh
python v2.py --output checkpoints/shakespeare.pt
```

The script uses the first 90% of the text for training and the final 10% for validation. Each optimizer step samples 32 training passages of 128 characters, giving 4,096 next-character predictions per update. AdamW updates the weights for 5,000 steps at a learning rate of 0.0003. These settings are defined at the top of [v2.py](v2.py).

At step 0, every 250 steps, and after the final update, the script estimates training and validation loss using 10 randomly sampled batches from each split. Lower validation loss means better predictions on the held-out passages. Because each evaluation draws fresh batches, the reported loss can fluctuate.

The script keeps the weights with the lowest observed validation loss in memory. When training finishes, it writes those weights, the architecture settings, the character vocabulary, the selected step, and its validation loss to the checkpoint, then prints a sample. The default output path is `minigpt.pt`. Use `--output` to choose another filename. To sample from your own run later, use `python v2.py --load checkpoints/shakespeare.pt`.
