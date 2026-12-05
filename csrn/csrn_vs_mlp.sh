#!/bin/bash
#
#SBATCH -c 12


srun -v /cm/shared/apps/matlab/R2017a/bin/matlab -nodisplay -nosplash -r main
