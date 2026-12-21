# 5.2 Train virtual staining models

Train a model to predict one fluorescence channel from U2-OS brightfield tiles.
In a separate Python 3.12 environment, use a [virtual_stain_flow](https://github.com/WayScience/virtual_stain_flow) checkout with [#48](https://github.com/WayScience/virtual_stain_flow/pull/48) and [#49](https://github.com/WayScience/virtual_stain_flow/pull/49).

```bash
python -m pip install -e ../virtual_stain_flow torch==2.15.0 torchvision==0.29.2 torchmetrics==1.9.0 monai==1.6.2
bash 5.train_eval_vs_models/5.2.train.sh
```

The default run trains UNeXt on density 1000 for IllumDNA with L1 − MS-SSIM for 500 epochs using the [PedCP90 training bucket](https://huggingface.co/buckets/wli51/pedcp90-train).
Use `--data-parent /path/to/pedcp90-train` for a local copy or `--smoke` for one short epoch.
Use `--all` for all 75 runs in sequence, or schedule each `--model`, `--density`, and `--target-channel` combination separately.

Under `<large_output_root>/pedcp_train/`, `mlruns/` stores losses, previews, and checkpoints, and `manifests/` records split membership and run settings.
