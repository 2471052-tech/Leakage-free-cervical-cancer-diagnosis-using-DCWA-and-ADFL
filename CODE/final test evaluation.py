test_loader = make_loader(test_df, DATA)
summary = []
for d in sorted(RUNS.iterdir()):
    if not (d / 'best.pt').exists(): continue
    ck = torch.load(d / 'best.pt', map_location=DEVICE, weights_only=False)
    cfg = ck['config']
    if cfg.get('baseline'):
        model = timm.create_model(cfg['arch'], pretrained=False, num_classes=len(CLASSES))
    else:
        model = build_model(num_classes=len(CLASSES), use_dcwa=cfg['use_dcwa'])
    model.load_state_dict(ck['model']); model.to(DEVICE)
    tm, y, p, cm = evaluate(model, test_loader)
    (d / 'test_metrics.json').write_text(json.dumps(tm, indent=2))
    np.savetxt(d / 'test_confusion_matrix.csv', cm, fmt='%d', delimiter=',')
    np.save(d / 'test_preds.npy', p)
    (d / 'test_report.txt').write_text(classification_report(y, p, target_names=CLASSES, digits=4))
    summary.append(dict(run=d.name, best_epoch=ck['epoch'], **tm))
res = pd.DataFrame(summary).sort_values('run'); res.to_csv(ROOT / 'results_summary.csv', index=False)
res
