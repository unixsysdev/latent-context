from PIL import Image, ImageDraw, ImageFont
import platform

# --- 1. THE TARGET CODE (60 Lines of dense PyTorch logic) ---
# This is a dummy implementation of a Llama-style Attention Block
CODE_TO_RENDER = """
class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        # flash attention make GPU go brrrrr but support is only in PyTorch >= 2.0
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            # causal mask to ensure that attention is only applied to the left in the input sequence
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v  = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        if self.flash:
            # efficient attention using Flash Attention CUDA kernels
            y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0, is_causal=True)
        else:
            # manual implementation of attention
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y

def estimate_loss(model, eval_iters):
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            with torch.no_grad():
                logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out
"""

# --- 2. CONFIGURATION ---
IMG_SIZE = 1024
BG_COLOR = (255, 255, 255) # White
TEXT_COLOR = (0, 0, 0)     # Black
FONT_SIZE = 14             # Small enough to fit, big enough to read
PADDING = 20

# --- 3. RENDERING ---
def generate_code_image():
    # Create canvas
    image = Image.new('RGB', (IMG_SIZE, IMG_SIZE), color=BG_COLOR)
    draw = ImageDraw.Draw(image)
    
    # Try to load a monospace font
    try:
        # Common paths for Linux/Mac/Windows
        font_names = [
            "Consolas.ttf", "Courier New.ttf", "LiberationMono-Regular.ttf", 
            "Menlo.ttc", "DejaVuSansMono.ttf", "arial.ttf"
        ]
        font = None
        for fn in font_names:
            try:
                font = ImageFont.truetype(fn, FONT_SIZE)
                break
            except OSError:
                continue
        
        if font is None:
            # Fallback to default if no system fonts found (might be tiny)
            font = ImageFont.load_default()
            print("Warning: Using default PIL font (might be small).")
            
    except Exception as e:
        print(f"Font loading error: {e}")
        font = ImageFont.load_default()

    # Draw Text
    draw.text((PADDING, PADDING), CODE_TO_RENDER, fill=TEXT_COLOR, font=font)
    
    # Save
    output_filename = "code_artifact.png"
    image.save(output_filename)
    print(f"Success! Image saved to {output_filename}")
    print(f"Resolution: {image.size}")

if __name__ == "__main__":
    generate_code_image()
