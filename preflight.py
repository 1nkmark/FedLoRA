"""One isolated diagnostic task launched by table1. No formal checkpoints."""
import os, sys, tempfile, math
import numpy as np
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader
from fedclip.run import parser
from fedclip.runtime import Experiment
from fedclip.training import train
from fedclip.calibration import collect_moments
from fedclip.moments import sample_reference, g1_weights, CachedVisual
from fedclip.architecture import updates
from fedclip.evaluation import metrics
from fedclip.analysis import diagnostics

stage, ds, method, device = sys.argv[1:]
env = os.environ
if device == "cuda:0":
    assert torch.cuda.device_count() == 1
    print(stage, ds, method, env["CUDA_VISIBLE_DEVICES"], torch.cuda.get_device_name(0))
with tempfile.TemporaryDirectory(dir=env["CHECK"]) as tmp:
    data = env["CIFAR"] if ds == "cifar100" else env["PLACES"]
    opts = ["prepare", "--table1", "--dataset", ds, "--data", data,
            "--model-cache", env["MODEL"], "--output", tmp, "--device", device,
            "--method", method, "--stop-round", "1", "--workers", "0",
            "--seed", "42", "--data-seed", "42", "--concentration", "0.5"]
    if ds == "places":
        opts += ["--train-list", data+"/Places_LT_train.txt", "--test-list", data+"/Places_LT_test.txt"]
    args = parser().parse_args(opts)
    e = Experiment(args, prepare=True)
    clients = e.split["clients"]
    print("train/classes/clients", sum(map(len, clients)), len(e.classes), len(clients))
    assert len(clients) == 20 and len(e.split["participants"]) == 100
    model = e.model.eval()
    if stage == "one":
        with torch.no_grad():
            x = e.reference_data[next(c[0] for c in clients if c)][0][None].to(e.device)
            logits, _ = model(model.prefix(x))
            assert logits.shape == (1, len(e.classes)) and torch.isfinite(logits).all()
            print("logits", tuple(logits.shape))
    elif stage == "zero":
        assert method == "FedAvg"
        test = e.test_dataset()
        y = np.asarray(test.targets)
        np.testing.assert_array_equal(np.bincount(y), np.full(len(e.classes), 100))
        with torch.no_grad():
            enc = CachedVisual(model.visual, model.text_features,
                               {k:v.to(e.device) for k,v in updates(e.initial).items()})
            preds = []
            for i, (x, _) in enumerate(DataLoader(test, batch_size=64, shuffle=False, num_workers=2)):
                feats, _ = enc.forward(x.to(e.device), enc.base)
                scores = normalize(feats, dim=-1) @ enc.text.T
                assert torch.isfinite(scores).all()
                preds.append(scores.cpu().numpy().argmax(1))
                if i % 50 == 0:
                    print("batch", i)
        pred = np.concatenate(preds)
        assert len(pred) == len(y)
        result = metrics(pred, y, e.split)
        result.update(diagnostics(pred, y, pred, pred, e.split))
        ref = ([68.36,68.97,66.93,69.67,27.32] if ds=="cifar100"
               else [39.17,37.91,37.64,42.45,22.56])
        match = True
        for key, expected in zip(["All","Head","Middle","Tail","Balancedness_percent"], ref):
            value = result[key]
            print(f"{key} measured={value:.6f} draft={expected:.2f} diff_pp={value-expected:+.6f}")
            match &= f"{value:.2f}" == f"{expected:.2f}"
        print("DRAFT_MATCH" if match else "REVIEW_DIFFERENCE")
    else:
        if stage != "round":
            selected = [i for i,c in enumerate(clients) if len(c)>=32][:1 if stage=="batch" else 2]
            assert len(selected) == (1 if stage=="batch" else 2)
            e.split["participants"][0] = selected
            for i in selected:
                clients[i] = clients[i][:32]
        latest = train(e)
        saved = torch.load(latest, map_location="cpu", weights_only=False)
        row = saved["history"][0]
        print(row)
        assert saved["round"] == 1 and math.isfinite(row["loss"])
        assert row["trainable_parameters"] == (221184 if method=="FFA-LoRA" else 442368)
        assert row["images"] == ({"cifar100":10847,"places":62500}[ds] if stage=="round" else 32*len(selected))
        state = saved["state"]
        assert any(not torch.equal(v,e.initial[k]) for k,v in state.items())
        if stage != "batch":
            plan = sample_reference(clients, cap=1, seed=42) if stage=="smoke" else None
            enc, stats, plan, _, _ = collect_moments(e, state, plan)
            w = g1_weights(stats["M"], stats["S"])
            assert w.shape == (36,) and np.isfinite(w).all() and ((w>=0)&(w<=1)).all()
            with torch.no_grad():
                x = e.reference_data[int(plan["indices"][0])][0][None].to(e.device)
                for gates in (w, np.full(36,.5), np.repeat(np.linspace(0.,1.,12),3)):
                    feats, _ = enc.forward(x, enc.merge(gates))
                    assert torch.isfinite(feats).all()
            print("references, gate min/mean/max", len(plan["indices"]), w.min(), w.mean(), w.max())
    if device == "cuda:0":
        torch.cuda.synchronize()
        print("peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2))
    if stage == "zero" and not match:
        sys.exit("Review the displayed differences before training.")
    print("RUN_PASS", stage, ds, method)
