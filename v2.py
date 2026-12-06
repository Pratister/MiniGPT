import argparse
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.nn as nn
from torch.nn import functional as F

# hyperparameters
batch_size = 32 # how many independent sequences will we process in parallel?
block_size = 128 # what is the maximum context length for predictions?
max_iters = 5000
eval_interval = 250
learning_rate = 3e-4
device = 'mps' if torch.backends.mps.is_available() else 'cpu'
eval_iters = 10
n_embd = 192
n_head = 4
n_layer = 4
dropout = 0.1
# ------------

torch.manual_seed(1337)

def load_training_data():
    with open('input.txt', encoding='utf-8') as f:
        text = f.read()
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
    n = int(0.9 * len(data))
    return chars, data[:n], data[n:]


def get_batch(data):
    # generate a small batch of data of inputs x and targets y
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad() #telling PyTorch not to compute gradients will speed up this part
def estimate_loss(model, train_data, val_data):
    out = {}
    model.eval()
    for split, data in [('train', train_data), ('val', val_data)]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(data)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

class MultiHeadAttention(nn.Module):

    def __init__(self, n_embd, num_heads, head_size, dropout):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.num_heads, self.head_size).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout.p if self.training else 0.0
        )
        out = out.transpose(1, 2).reshape(B, T, C)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):

    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4*n_embd),
            nn.ReLU(),
            nn.Linear(4*n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self,x):
        return self.net(x)

class Block(nn.Module):

    def __init__(self, n_embd, num_heads, dropout):
        super().__init__()
        head_size = n_embd // num_heads
        self.sa = MultiHeadAttention(n_embd, num_heads, head_size, dropout)
        self.dropout = nn.Dropout(dropout)
        self.ffwd = FeedForward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd) #per token normalization, normalizing across b*t =32 dimension
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self,x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))  
        return x
    
class GPTLanguageModel(nn.Module):

    def __init__(self, vocab_size, block_size, n_embd, n_head, n_layer, dropout):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd) #final layer norm
        self.lm_head = nn.Linear(n_embd,vocab_size)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # idx and targets are both (B,T) tensor of integers
        token_embed = self.token_embedding_table(idx) # (B,T,C)
        # get the position embeddings
        pos_embed = self.position_embedding_table(torch.arange(T, device=idx.device)) # (T,C)
        x = token_embed + pos_embed # postional embeddings are broadcastead across the batch dimension and added to batch of token embeddings
        x = self.blocks(x) #()
        x = self.ln_f(x) # (B,T,C)
        logits = self.lm_head(x) # (B,T,vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            #crop idx to the last block_size tokens
            idx_cond = idx[:, -self.position_embedding_table.num_embeddings:]
            # get the predictions
            logits, loss = self(idx_cond)
            # focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx

@torch.inference_mode()
def sample(model, chars):
    model.eval()
    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    tokens = model.generate(context, max_new_tokens=500)[0].tolist()
    print(''.join(chars[i] for i in tokens))


def train(output):
    chars, train_data, val_data = load_training_data()
    config = dict(vocab_size=len(chars), block_size=block_size, n_embd=n_embd,
                  n_head=n_head, n_layer=n_layer, dropout=dropout)
    model = GPTLanguageModel(**config).to(device)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{count:,} trainable parameters on {device} | {max_iters:,} training steps", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    start = time.monotonic()
    step = 0
    best_val = float("inf")
    best_weights = None
    best_step = 0
    while step < max_iters:
        if step % eval_interval == 0:
            losses = estimate_loss(model, train_data, val_data)
            if losses["val"] < best_val:
                best_val = losses["val"].item()
                best_step = step
                best_weights = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            elapsed = (time.monotonic() - start) / 60
            print(f"step {step} | elapsed {elapsed:.2f} min | train loss {losses['train']:.4f}, "
                  f"val loss {losses['val']:.4f}", flush=True)

        xb, yb = get_batch(train_data)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        step += 1
        if device == 'mps' and step % 10 == 0:
            torch.mps.synchronize()

    losses = estimate_loss(model, train_data, val_data)
    elapsed = (time.monotonic() - start) / 60
    print(f"finished {step} steps | total time including validation {elapsed:.2f} min | "
          f"final val loss {losses['val']:.4f}", flush=True)
    if best_weights is not None and best_val < losses["val"]:
        model.load_state_dict(best_weights)
        print(f"Sampling from step {best_step} (val loss {best_val:.4f})")
    else:
        best_step = step
        best_val = losses["val"].item()

    checkpoint = {
        "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "config": config, "chars": chars, "step": best_step, "val_loss": best_val,
    }
    with NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        torch.save(checkpoint, temp_path)
        temp_path.replace(output)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Saved step {best_step} to {output.resolve()}", flush=True)
    sample(model, chars)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('minigpt.pt'), help='checkpoint destination')
    parser.add_argument('--load', type=Path, help='generate text from a saved checkpoint')
    args = parser.parse_args()
    if args.load:
        checkpoint = torch.load(args.load, map_location='cpu', weights_only=True)
        model = GPTLanguageModel(**checkpoint["config"])
        model.load_state_dict(checkpoint["model_state_dict"])
        sample(model.to(device), checkpoint["chars"])
    else:
        train(args.output)
