# Concrete Crack Classification on USC HPC

ISE 529 • Fall 2025

Classify concrete surface photographs as crack / no crack using a CNN trained from scratch with TensorFlow/Keras. Original source and result artifacts were recovered from the coursework directory.

## Architecture and execution

227 × 227 RGB inputs; pixel rescaling; four convolution/max-pooling blocks with 32, 64, 128 and 256 filters; dense 256, dropout 0.5, sigmoid output. Adam learning rate 0.0001, batch 32, seed 42, five epochs. Training used USC CARC CPU resources through Slurm. The supplied script uses fixed hyperparameters; a systematic search is not evidenced.

## Recorded results

40,000 images split into 32,000 training and 8,000 validation images. Recorded training accuracy: 99.68%; validation accuracy: 99.49% (7,959 / 8,000 correct). Positive-class precision 0.9972, recall 0.9924, F1 0.9948.

The original code calls the held-out data `test_ds`, but also passes it as validation_data to model.fit and monitors val_loss. Thus it is a validation set, not an independent final test set. Original filenames and metrics are retained for traceability. No new training was run for this publication.

## Run

Use Python 3.10 on a compatible Linux CPU environment:

```bash
pip install -r requirements.txt
python train.py
# On USC HPC, supply your own allocation and configure the conda environment:
sbatch --account=YOUR_ACCOUNT command.slurm
```

Place the separately obtained Concrete Crack Images for Classification dataset in `Concrete Crack Images for Classification/Positive` and `.../Negative`. Raw images and the large H5 model are excluded. The Slurm template removes the original allocation and home path; its conda installation path may need adaptation.

## Limitations

Image-level random split may not represent generalization to new structures or acquisition conditions. A stronger evaluation would reserve an untouched, source-grouped test set and compare baselines. This upload preserves the original experiment rather than inventing new results.


[Download source and evidence package](concrete-crack-classification.zip)

[Browse training code](cnn_train.py)

![Validation confusion matrix](cnn_validation_confusion.png)

![Loss curves](cnn_loss_curves.png)
