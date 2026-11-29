#!/bin/bash
# Link the project's trainer classes into the installed nnU-Net package so nnUNetv2_train can find them.
set -eu
cd "$(dirname "$0")/.."
source env.sh
N=$(python -c "import nnunetv2, os; print(os.path.dirname(nnunetv2.__file__))")
ln -sf "$PWD/scripts/trainers/deltams_trainers.py" "$N/training/nnUNetTrainer/variants/deltams_trainers.py"
python -c "
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class
import nnunetv2, os
for c in ['nnUNetTrainerDiceCELoss_noSmooth_rep2', 'nnUNetTrainerDA5_DiceCELoss_noSmooth_rep1']:
    k = recursive_find_python_class(os.path.join(nnunetv2.__path__[0], 'training', 'nnUNetTrainer'), c,
                                    'nnunetv2.training.nnUNetTrainer')
    print(c, '->', k)
"
