# MiniGPT Shakespeare

MiniGPT is a 1,827,137-parameter, decoder-only Transformer trained from scratch on Tiny Shakespeare. It learns to predict the next character in a passage and generates dialogue one character at a time. The PyTorch implementation is in [v2.py](v2.py). Download the trained weights from [Pratister/minigpt-shakespeare on Hugging Face](https://huggingface.co/Pratister/minigpt-shakespeare/tree/main).

## Run the Shakesphere desktop app

The desktop app runs on macOS. It needs Swift and the macOS SDK from the Xcode Command Line Tools, plus a Python environment with PyTorch. Check Swift with `swift --version`. If the command is unavailable, install the tools with `xcode-select --install` and check again. The existing Qwen environment supplies Python and PyTorch.

Run the app from this project directory:

```sh
cd /Users/pratyushpaudel.exe/Documents/Programming/MiniGPT
~/qwen-env/bin/python shakesphere.py
```

Keep `minigpt.pt` in the same directory as `shakesphere.py`. If needed, download it with:

```sh
curl -fL https://huggingface.co/Pratister/minigpt-shakespeare/resolve/main/minigpt.pt -o minigpt.pt
```

Enter a positive whole number in **Characters**, then press Return or select **Generate**. The app displays that many newly generated characters. The first request loads the checkpoint, and later requests reuse the loaded model. Closing the window ends the worker process.

You do not need to run `Window.swift` separately. The launch command starts it through `/usr/bin/swift` and selects the installed macOS SDK that matches your macOS major version when one is available. Swift may take a moment to compile the window on launch. If Swift reports an SDK/compiler mismatch, check the installed Command Line Tools with `xcode-select -p` and update them to a compatible version.

### App architecture

- [window.html](window.html) contains the dark interface, input validation, and passage display.
- [Window.swift](Window.swift) is the native macOS program. It creates a Cocoa window, loads `window.html` in a WebKit view, receives the character count through WebKit's JavaScript message handler, and starts the Python worker on the first request. It sends counts to the worker through standard input and reads JSON replies from standard output without blocking the window.
- [shakesphere.py](shakesphere.py) launches the Swift window with the current Python interpreter. In `--worker` mode, it reads counts from standard input, loads `minigpt.pt`, generates text, and returns JSON through standard output.
- [v2.py](v2.py) defines the Transformer and its `generate` method. The worker starts with a newline token and omits that seed when decoding, so the displayed passage has the requested length.

## Generate text in the terminal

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
