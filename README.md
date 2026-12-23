# Continual Learning on CIFAR-10: EWC vs. LwF vs. Co²L

When a neural network trained on one task is trained on a new one, it tends to forget the first. This is known as **catastrophic forgetting**. This project implements three continual learning methods from their papers, in PyTorch, and compares them against naive fine-tuning on a sequence of five tasks.

> 📄 **The complete report for this project, which includes methodology, results and analysis, can be found [here (English translation)](report/Report_EN.pdf) or [here (original Spanish version)](report/Informe_ES.pdf).**

*Advanced Computer Vision, Universidad de San Andrés. By Manuel Ramirez Silva and Felipe Laffaye.*

## The problem

CIFAR-10 is split into five tasks of two classes each, learned one after another. Every method is evaluated in two settings:

- **Task-IL (task-incremental):** the model is told which task an image belongs to, so it only chooses between two classes.
- **Class-IL (class-incremental):** the model is not told, so it must choose among every class seen so far. This is much harder.

## Methods

All methods start from the same backbone: a ResNet-18 adapted to 32×32 images and pre-trained on the first task with a supervised contrastive loss. A classification head on the frozen backbone reaches 99.10% on that task.

| Method | How it fights forgetting |
|---|---|
| **Fine-tuning** | It doesn't. This is the baseline |
| **EWC** (Elastic Weight Consolidation) | Penalizes changes to the weights that mattered most for earlier tasks, as measured by the Fisher information |
| **LwF** (Learning without Forgetting) | Uses the old model's outputs on the new data as soft targets |
| **Co²L** (Contrastive Continual Learning) | Learns contrastive embeddings, distills them from the old model, and replays a small buffer of past samples |

Hyperparameters were chosen through grid searches covering 255 configurations (about 43.6 GPU-hours).

## Results

Accuracy after learning all five tasks:

| Method | Class-IL | Task-IL |
|---|---:|---:|
| Fine-tuning | 19.58% | 75.19% |
| EWC | 19.48% | 72.35% |
| LwF | 19.40% | 84.71% |
| **Co²L** | **45.08%** | 83.13% |
| Co²L (λ = 2) | 40.52% | **85.89%** |

![Class-IL and Task-IL accuracy as tasks are added](report/figs/accuracy_curves_all_configs.png)

## Conclusions

- **Only Co²L reduced forgetting in Class-IL.** EWC and LwF were practically indistinguishable from doing nothing, across every configuration tried.
- **Recency bias is the likely explanation.** Without seeing old data, the classifier drifts towards the classes of the latest task. Co²L is the only method here that replays past samples.
- **Knowing the task makes the problem far easier.** In Task-IL, LwF is competitive with Co²L without storing any past data.
- **Keeping the projection layers helped.** They are normally discarded after contrastive pre-training, but keeping them improved results, plausibly because they act as extra layers of the classification head.
- **The original Co²L results were not fully matched:** 45% against the paper's 47–52% in Class-IL. The report discusses possible causes.

## Repository structure

```
├── tp1_continual_learning.ipynb   # Full pipeline, from pre-training to plots
├── compare_methods.py             # Runs all four methods and plots the comparison
├── data/prepare_cifar10.py        # Splits CIFAR-10 into five tasks
├── models/
│   ├── train_backbone.py          # ResNet-18 and supervised contrastive pre-training
│   ├── train_head.py              # Classification head on the frozen backbone
│   ├── finetune.py, ewc.py, lwf.py, co2l.py
│   ├── replay_buffer.py           # Reservoir-sampling memory used by Co²L
│   └── evaluate.py                # Class-IL and Task-IL evaluation
├── graphs/                        # Output of an individual run
└── report/                        # Full report (English and Spanish)
```

## Running it

```bash
pip install -r requirements.txt matplotlib scikit-learn

# Download CIFAR-10 into data/
python -c "from torchvision.datasets import CIFAR10; CIFAR10('./data', download=True)"

# Pre-train the backbone (writes backbone.pth)
python -m models.train_backbone

# Train and compare all four methods
python compare_methods.py
```

To redraw the plots from saved results without retraining, use `python compare_methods.py --skip-training` (it still needs CIFAR-10 downloaded). A CUDA GPU is used if available, and is strongly recommended.

The default hyperparameters in the script and notebook differ from the final ones in the report, so `graphs/` does not match the table above exactly. The report's configurations are listed in its Table 1.

## References

- Kirkpatrick et al., [Overcoming catastrophic forgetting in neural networks](https://arxiv.org/abs/1612.00796) (EWC)
- Li & Hoiem, [Learning without Forgetting](https://arxiv.org/abs/1606.09282) (LwF)
- Cha et al., [Co²L: Contrastive Continual Learning](https://arxiv.org/abs/2106.14413)
