def patchify(x, p=PATCH):
    B, C, H, W = x.shape
    x = x.unfold(2, p, p).unfold(3, p, p)                       # B,C,H/p,W/p,p,p
    return x.permute(0, 2, 3, 1, 4, 5).reshape(B, (H // p) * (W // p), C * p * p)

def unpatchify(t, H=IMG, W=IMG, p=PATCH, C=3):
    B = t.shape[0]
    return t.reshape(B, H // p, W // p, C, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, C, H, W)

xb, _ = next(iter(val_loader))
pt = patchify(xb)
assert pt.shape == (xb.shape[0], (IMG // PATCH) ** 2, 3 * PATCH * PATCH)
assert torch.equal(unpatchify(pt), xb), 'patching is not lossless'

grid = IMG // PATCH
for stage in range(4):
    assert grid % WINDOW == 0, f'stage {stage}: grid {grid} not divisible by window {WINDOW}'
    print(f'stage {stage}: {grid}x{grid} tokens -> {(grid // WINDOW) ** 2} windows of {WINDOW}x{WINDOW}')
    grid //= 2
print('patches/image:', (IMG // PATCH) ** 2, '| total patches in dataset:', f'{len(df) * (IMG // PATCH) ** 2:,}')
