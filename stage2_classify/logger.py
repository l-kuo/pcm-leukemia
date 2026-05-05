import os
import errno
import torch
from tensorboardX import SummaryWriter


class Logger:
    """TensorBoard logger and model checkpoint saver."""

    def __init__(self, experiment_name, dataset_name):
        self.experiment_name = experiment_name
        self.dataset_name = dataset_name
        self.writer = SummaryWriter(comment=f"{experiment_name}_{dataset_name}")

    def loss_log(self, train_loss, val_loss, epoch):
        self.writer.add_scalars(
            "Loss/train_vs_val",
            {"train": train_loss, "val": val_loss},
            epoch,
        )

    def acc_log(self, train_acc, val_acc, epoch):
        self.writer.add_scalars(
            "Accuracy/train_vs_val",
            {"train": train_acc, "val": val_acc},
            epoch,
        )

    def save_checkpoint(self, model, epoch):
        out_dir = os.path.join("saved", self.experiment_name)
        _makedirs(out_dir)
        path = os.path.join(out_dir, f"Ep.{epoch}.pth")
        torch.save(model.state_dict(), path)
        return path

    def close(self):
        self.writer.close()


def _makedirs(path):
    try:
        os.makedirs(path)
    except OSError as e:
        if e.errno != errno.EEXIST:
            raise
