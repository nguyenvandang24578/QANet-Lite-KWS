import torch


def build_lr_scheduler(optimizer, args):
    """Per-epoch learning-rate scheduler shared by standard and KD training.

    --lr_sched multistep (default, original recipe): halve the LR every
        `lrscheduler_step` epochs from `lrscheduler_start` on. With start=10,
        step=5 the LR is ~1e-6 by epoch 60, so the last ~60 epochs barely train.
    --lr_sched cosine: cosine annealing from `lr` to 0 over `n_epochs`
        (stepped once per epoch), keeping a useful LR for the whole run.
    """
    sched = getattr(args, 'lr_sched', 'multistep')
    if sched == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.n_epochs, eta_min=0.0)
    if sched == 'multistep':
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer, list(range(args.lrscheduler_start, 1000, args.lrscheduler_step)),
            gamma=args.lrscheduler_decay)
    raise ValueError(f"Unknown --lr_sched {sched!r} (use 'multistep' or 'cosine')")
