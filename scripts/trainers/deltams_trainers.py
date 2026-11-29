"""Project trainer classes for nnU-Net v2 (DECISIONS.md, nodes E1c and E3).

nnU-Net finds trainers by class name inside its own package, so this file is linked into
nnunetv2/training/nnUNetTrainer/variants/ (see scripts/install_trainers.sh). Each class name gets its own
output folder, which is how repeat runs of the same recipe are kept apart. nnU-Net training is unseeded, so
repeat runs differ in initialisation and augmentation.
"""

from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerDA5 import nnUNetTrainerDA5
from nnunetv2.training.nnUNetTrainer.variants.loss.nnUNetTrainerDiceLoss import nnUNetTrainerDiceCELoss_noSmooth


# E1c: exact repeats of the E1b recipe (soft Dice without smoothing + cross-entropy, default augmentation)
class nnUNetTrainerDiceCELoss_noSmooth_rep2(nnUNetTrainerDiceCELoss_noSmooth):
    pass


class nnUNetTrainerDiceCELoss_noSmooth_rep3(nnUNetTrainerDiceCELoss_noSmooth):
    pass


# E3: nnU-Net's stronger augmentation (DA5) with the E1b loss
class nnUNetTrainerDA5_DiceCELoss_noSmooth(nnUNetTrainerDA5):
    _build_loss = nnUNetTrainerDiceCELoss_noSmooth._build_loss


class nnUNetTrainerDA5_DiceCELoss_noSmooth_rep1(nnUNetTrainerDA5_DiceCELoss_noSmooth):
    pass


class nnUNetTrainerDA5_DiceCELoss_noSmooth_rep2(nnUNetTrainerDA5_DiceCELoss_noSmooth):
    pass


class nnUNetTrainerDA5_DiceCELoss_noSmooth_rep3(nnUNetTrainerDA5_DiceCELoss_noSmooth):
    pass
