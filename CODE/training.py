@torch.no_grad()
def evaluate(model, loader):
    model.eval(); ys, ps = [], []
    for x, y in loader:
        with torch.autocast('cuda', dtype=torch.float16, enabled=DEVICE == 'cuda'):
            lg = logits_of(model(x.to(DEVICE, non_blocking=True)))
        ps.append(lg.argmax(1).cpu()); ys.append(y)
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    cm = confusion_matrix(y, p, labels=range(len(CLASSES)))
    tp = np.diag(cm); fn = cm.sum(1) - tp; fp = cm.sum(0) - tp; tn = cm.sum() - tp - fn - fp
    met = dict(acc=float((y == p).mean()), macro_f1=float(f1_score(y, p, average='macro')),
               sensitivity=float(np.mean(tp / np.maximum(tp + fn, 1))),
               specificity=float(np.mean(tn / np.maximum(tn + fp, 1))))
    return met, y, p, cm

MANIFEST_SHA = (SPLIT_DIR / 'split_manifest.sha256').read_text()

def run_experiment(name, model_fn, crit_fn, epochs, patience=None, seed=SEED, cfg=None):
    out = RUNS / name; out.mkdir(exist_ok=True)
    if (out / 'DONE').exists():
        print(f'[{name}] already finished'); return out
    seed_everything(seed)
    model = model_fn().to(DEVICE); crit = crit_fn()
    if hasattr(crit, 'to'): crit = crit.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=DEVICE == 'cuda')
    start, best, bad, hist = 0, -1.0, 0, []

    if (out / 'last.pt').exists():                                   # resume
        s = torch.load(out / 'last.pt', map_location=DEVICE, weights_only=False)
        model.load_state_dict(s['model']); opt.load_state_dict(s['opt']); sched.load_state_dict(s['sched'])
        scaler.load_state_dict(s['scaler']); start, best, bad, hist = s['epoch'] + 1, s['best'], s['bad'], s['hist']
        crit.load_state_dict(s['crit'])
        print(f'[{name}] resumed at epoch {start}')

    for ep in range(start, epochs):
        t0 = time.time(); model.train(); tl, n = 0.0, 0
        if hasattr(crit, 'set_epoch'): crit.set_epoch(ep, epochs)
        for x, y in train_loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16, enabled=DEVICE == 'cuda'):
                lg = logits_of(model(x))
            loss = crit(lg.float(), y)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            tl += loss.item() * len(y); n += len(y)
        sched.step()
        vm, *_ = evaluate(model, val_loader)
        hist.append(dict(epoch=ep + 1, train_loss=tl / n, **{f'val_{k}': v for k, v in vm.items()}, sec=time.time() - t0))
        print(f"[{name}] ep {ep + 1}/{epochs} loss {tl / n:.4f} val_acc {vm['acc']:.4f} val_f1 {vm['macro_f1']:.4f}")

        if vm['macro_f1'] > best:
            best, bad = vm['macro_f1'], 0
            torch.save(dict(model=model.state_dict(), epoch=ep + 1, val_metrics=vm, classes=CLASSES,
                            config=dict(cfg or {}, name=name, seed=seed, img=IMG, patch=PATCH, window=WINDOW),
                            manifest_sha256=MANIFEST_SHA), out / 'best.pt')
        else:
            bad += 1
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), crit=crit.state_dict(), epoch=ep, best=best, bad=bad, hist=hist), out / 'last.pt')
        pd.DataFrame(hist).to_csv(out / 'history.csv', index=False)
        if patience and bad >= patience:
            print(f'[{name}] early stop'); break
    (out / 'DONE').write_text('ok'); return out
