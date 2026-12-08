# Models Folder Guide

Place or reference model files used by the workflow:

- DR classifier export: `export.pkl` (typically stored in diabetic dataset root)
- CIDNet enhancer checkpoint: e.g., `weights/LOLv1/wo_perc.pth`

By default, scripts use absolute paths inherited from current working setup.
Use CLI args to change paths per environment.
