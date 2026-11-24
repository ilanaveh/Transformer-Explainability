"""Expand model/sigma settings into ordered runs."""
import argparse


def model_runs(args):
    """Create independent scalar checkpoint/blur arguments for each model."""
    checkpoints = args.checkpoints or [None]
    if getattr(args, 'all_blurs', False):
        for model_index, checkpoint in enumerate(checkpoints):
            for blur in dict.fromkeys(args.blurs):
                run = argparse.Namespace(**vars(args))
                run.checkpoint = checkpoint
                run.blur = blur
                run.model_index = model_index
                yield run
        return
    if len(args.blurs) not in (1, len(checkpoints)):
        raise ValueError('Give one blur for all models, or one blur per checkpoint.')
    blurs = args.blurs * len(checkpoints) if len(args.blurs) == 1 else args.blurs
    for model_index, (checkpoint, blur) in enumerate(zip(checkpoints, blurs)):
        run = argparse.Namespace(**vars(args))
        run.checkpoint = checkpoint
        run.blur = blur
        run.model_index = model_index
        yield run
