# -*- coding: utf-8 -*-
import argparse
import copy
import os
import random
from collections import defaultdict
from datetime import datetime
from timeit import default_timer as timer

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, precision_recall_fscore_support, roc_auc_score
from torch import nn, optim
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.loader import DataLoader

from datasets.ABIDEDataset import ABIDEDataset
from datasets.utils import train_test_splitKFold
from model.HLBG import HLBG
from model.position_encoding import POSENCODINGS
from model.utils import count_parameters


def isfloat(value):
    try:
        float(value)
        return True
    except ValueError:
        return False


def str2bool(value):
    if isinstance(value, bool):
        return value
    lowered = value.lower()
    if lowered in ("yes", "true", "t", "y", "1"):
        return True
    if lowered in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got '{value}'.")


def load_args():
    parser = argparse.ArgumentParser(
        description="Navigating Hierarchy: Hyperbolic Learning on Brain Graphs for Disorder Diagnosis",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument(
        "--dataset",
        type=str,
        default="ABIDE",
        help="name of dataset (e.g., ABIDE or MDD)",
    )
    parser.add_argument(
        "--root_dir",
        type=str,
        default=None,
        help="dataset root path (defaults to ./data/<dataset>)",
    )
    parser.add_argument("--num-layers", type=int, default=2, help="number of subgraph encoder layers")
    parser.add_argument("--dim-hidden", type=int, default=256, help="hidden dimension")
    parser.add_argument("--dropout", type=float, default=0.2, help="dropout rate")
    parser.add_argument("--epochs", type=int, default=70, help="number of epochs")
    parser.add_argument("--Kfold", type=int, default=10, help="number of folds")
    parser.add_argument("--lr", type=float, default=0.0001, help="initial learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-6, help="weight decay")
    parser.add_argument("--batch-size", type=int, default=64, help="batch size")
    parser.add_argument(
        "--pe",
        type=str,
        default="rw+mni",
        choices=list(POSENCODINGS.keys()),
        help="which absolute positional encoding to use",
    )
    parser.add_argument("--pe-dim", type=int, default=33, help="dimension for absolute PE")
    parser.add_argument("--outdir", type=str, default="./model/logs", help="log output directory")
    parser.add_argument(
        "--results_dir",
        type=str,
        default="./results",
        help="summary results output directory",
    )
    parser.add_argument(
        "--save_logs",
        type=str2bool,
        default=False,
        help="whether to save training logs and checkpoints",
    )
    parser.add_argument("--warmup", type=int, default=None, help="number of warmup iterations")

    # Subgraph-aware attention (MSB) hyperparameters
    parser.add_argument(
        "--MSB-num-bottlenecks",
        type=int,
        default=10,
        help="number of bottlenecks for MSB",
    )

    # Hyperbolic hierarchy and aggregation hyperparameters
    parser.add_argument("--curv_init", type=float, default=1.3, help="initial Lorentz curvature")
    parser.add_argument("--entail_weight", type=float, default=0.4, help="ROI-to-community entailment weight")
    parser.add_argument("--entail_weight_1", type=float, default=0.3, help="community-to-brain entailment weight")
    parser.add_argument("--weight_att", type=float, default=0.4, help="self-attention residual weight")

    parser.add_argument(
        "--KFold_random_state",
        type=int,
        default=42,
        help="random state for KFold split",
    )

    args = parser.parse_args()
    if args.root_dir is None:
        args.root_dir = os.path.join(".", "data", args.dataset)

    args.use_cuda = torch.cuda.is_available()

    if args.outdir != "" and args.save_logs:
        pedir = "None" if args.pe is None else f"{args.pe}_{args.pe_dim}"
        exp_name = (
            f"seed{args.seed}_layers{args.num_layers}_dim{args.dim_hidden}_"
            f"drop{args.dropout}_lr{args.lr}"
        )
        args.outdir = os.path.join(args.outdir, args.dataset, pedir, exp_name)
        os.makedirs(args.outdir, exist_ok=True)

    return args


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    os.environ["PYTHONHASHSEED"] = str(seed)


def train_epoch(model, loader, criterion, optimizer, lr_scheduler, epoch, warmup=None, use_cuda=False):
    model.train()

    total_loss = 0.0
    total_ce_loss = 0.0
    total_hier_loss = 0.0
    total_correct = 0
    n_sample = 0

    tic = timer()
    for i, data in enumerate(loader):
        if warmup is not None:
            iteration = epoch * len(loader) + i
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr_scheduler(iteration)

        if use_cuda:
            data = data.cuda()

        optimizer.zero_grad()
        output, l_hier = model(data)
        ce_loss = criterion(output, data.y)
        loss = ce_loss + l_hier

        loss.backward()
        optimizer.step()

        batch_n = data.num_graphs
        n_sample += batch_n
        total_loss += loss.item() * batch_n
        total_ce_loss += ce_loss.item() * batch_n
        total_hier_loss += l_hier.item() * batch_n
        _, predicted = torch.max(output.data, 1)
        total_correct += (predicted == data.y).sum().item()

    toc = timer()
    avg_loss = total_loss / n_sample
    avg_ce_loss = total_ce_loss / n_sample
    avg_hier_loss = total_hier_loss / n_sample
    accuracy = total_correct / n_sample
    print(
        f"Train loss: {avg_loss:.4f} (ce: {avg_ce_loss:.4f}, hier: {avg_hier_loss:.4f}) "
        f"Train acc: {accuracy:.4f} time: {toc - tic:.2f}s"
    )

    return avg_loss, avg_ce_loss, avg_hier_loss, accuracy


def eval_epoch(model, loader, criterion, use_cuda=False, split="Val"):
    model.eval()
    total_loss = 0.0
    total_ce_loss = 0.0
    total_hier_loss = 0.0
    total_correct = 0
    n_sample = 0
    labels = []
    result = []

    tic = timer()
    with torch.no_grad():
        for data in loader:
            if use_cuda:
                data = data.cuda()

            output, l_hier = model(data)
            ce_loss = criterion(output, data.y)
            loss = ce_loss + l_hier

            batch_n = data.num_graphs
            n_sample += batch_n
            total_loss += loss.item() * batch_n
            total_ce_loss += ce_loss.item() * batch_n
            total_hier_loss += l_hier.item() * batch_n
            _, predicted = torch.max(output.data, 1)
            total_correct += (predicted == data.y).sum().item()
            result += F.softmax(output, dim=1)[:, 1].tolist()
            labels += data.y.tolist()

    toc = timer()
    auc = roc_auc_score(labels, result)
    preds = (np.array(result) > 0.5).astype(np.int64)
    labels_arr = np.array(labels)

    metric = precision_recall_fscore_support(
        labels_arr, preds, average="macro", zero_division=0
    )
    report = classification_report(
        labels_arr, preds, output_dict=True, zero_division=0
    )

    recall = [0.0, 0.0]
    for k, v in report.items():
        if isfloat(k):
            recall[int(float(k))] = v["recall"]

    avg_loss = total_loss / n_sample
    avg_ce_loss = total_ce_loss / n_sample
    avg_hier_loss = total_hier_loss / n_sample
    accuracy = total_correct / n_sample
    print(
        f"{split} loss: {avg_loss:.4f} (ce: {avg_ce_loss:.4f}, hier: {avg_hier_loss:.4f}) "
        f"acc: {accuracy:.4f} auc: {auc:.4f} time: {toc - tic:.2f}s"
    )

    return avg_loss, avg_ce_loss, avg_hier_loss, accuracy, [auc] + list(metric) + recall


def main():
    args = load_args()
    set_seed(args.seed)
    print(args)

    generator = torch.Generator()
    generator.manual_seed(args.seed)

    dataset = ABIDEDataset(args.root_dir, "filt_noglobal/raw")

    tr_index, te_index = train_test_splitKFold(
        kfold=args.Kfold,
        random_state=args.KFold_random_state,
        n_sub=len(dataset),
    )

    acc_list = []
    auc_list = []
    sen_list = []
    spec_list = []
    rec_list = []
    pre_list = []
    f1_list = []
    all_loss_records = []

    save_dir = os.path.join(args.results_dir, args.dataset) if args.results_dir else ""
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    for fold in range(args.Kfold):
        fold_outdir = os.path.join(args.outdir, f"{args.Kfold}Fold", f"fold_{fold + 1}")
        writer = None
        if args.save_logs:
            os.makedirs(fold_outdir, exist_ok=True)
            writer = SummaryWriter(os.path.join(fold_outdir, "tensorboard_log"))

        train_loader = DataLoader(
            dataset[tr_index[fold]],
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=True,
            generator=generator,
            num_workers=0,
        )
        test_loader = DataLoader(
            dataset[te_index[fold]],
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=0,
        )

        print(dataset[tr_index[fold]][0])

        model = HLBG(
            in_size=dataset.num_node_features,
            num_class=2,
            d_model=args.dim_hidden,
            dropout=args.dropout,
            num_layers=args.num_layers,
            pe=args.pe,
            pe_dim=args.pe_dim,
            MSB_num_bottlenecks=args.MSB_num_bottlenecks,
            curv_init=args.curv_init,
            entail_weight=args.entail_weight,
            entail_weight_1=args.entail_weight_1,
            weight_att=args.weight_att,
        )

        if args.use_cuda:
            model.cuda()
        print(f"Total number of parameters: {count_parameters(model)}")

        criterion = nn.CrossEntropyLoss(reduction="mean")
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        if args.warmup is None:
            lr_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=0.5, patience=10, min_lr=1e-5
            )
        else:
            lr_steps = (args.lr - 1e-6) / args.warmup
            decay_factor = args.lr * args.warmup ** 0.5

            def lr_scheduler(step):
                if step < args.warmup:
                    return 1e-6 + step * lr_steps
                return decay_factor * step ** -0.5

        print(f"Training... fold: {fold + 1}")

        best_test_acc = 0.0
        best_model = None
        best_epoch = 0
        logs = defaultdict(list)
        start_time = timer()
        min_best_epoch = 5 if args.epochs > 6 else -1

        for epoch in range(args.epochs):
            current_lr = optimizer.param_groups[0]["lr"]
            print(f"Epoch {epoch + 1}/{args.epochs}, LR {current_lr:.6f}")

            train_loss, train_ce_loss, train_hier_loss, train_acc = train_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                lr_scheduler,
                epoch,
                warmup=args.warmup,
                use_cuda=args.use_cuda,
            )
            test_loss, test_ce_loss, test_hier_loss, test_acc, test_result = eval_epoch(
                model, test_loader, criterion, args.use_cuda, split="Test"
            )

            if args.warmup is None:
                lr_scheduler.step(test_acc)

            all_loss_records.append(
                {
                    "fold": fold + 1,
                    "epoch": epoch + 1,
                    "lr": current_lr,
                    "train_loss": train_loss,
                    "train_ce_loss": train_ce_loss,
                    "train_hier_loss": train_hier_loss,
                    "train_acc": train_acc,
                    "test_loss": test_loss,
                    "test_ce_loss": test_ce_loss,
                    "test_hier_loss": test_hier_loss,
                    "test_acc": test_acc,
                    "test_auc": test_result[0],
                }
            )

            if args.save_logs:
                logs["epoch"].append(epoch + 1)
                logs["train_loss"].append(train_loss)
                logs["train_ce_loss"].append(train_ce_loss)
                logs["train_hier_loss"].append(train_hier_loss)
                logs["train_acc"].append(train_acc)
                logs["test_loss"].append(test_loss)
                logs["test_ce_loss"].append(test_ce_loss)
                logs["test_hier_loss"].append(test_hier_loss)
                logs["test_acc"].append(test_acc)
                writer.add_scalars("loss", {"train_loss": train_loss, "test_loss": test_loss}, epoch)
                writer.add_scalars("ce_loss", {"train_ce_loss": train_ce_loss, "test_ce_loss": test_ce_loss}, epoch)
                writer.add_scalars(
                    "hier_loss",
                    {"train_hier_loss": train_hier_loss, "test_hier_loss": test_hier_loss},
                    epoch,
                )
                writer.add_scalars("acc", {"train_acc": train_acc, "test_acc": test_acc}, epoch)
                writer.add_scalars("auc", {"test_auc": test_result[0]}, epoch)
                writer.add_scalars("sen", {"test_sen": test_result[-1]}, epoch)
                writer.add_scalars("spec", {"test_spec": test_result[-2]}, epoch)

            if best_test_acc <= test_acc and epoch > min_best_epoch:
                best_test_acc = test_acc
                best_epoch = epoch + 1
                best_model = copy.deepcopy(model.state_dict())

        if writer is not None:
            writer.close()

        total_time = timer() - start_time
        print()
        print(f"best epoch: {best_epoch} best test acc: {best_test_acc:.4f}")

        if best_model is not None:
            model.load_state_dict(best_model)

        print("Testing...")
        test_loss, _, _, test_acc, test_result = eval_epoch(
            model, test_loader, criterion, args.use_cuda, split="Test"
        )

        if save_dir:
            pd.DataFrame(all_loss_records).to_csv(
                os.path.join(save_dir, "loss_history.csv"), index=False
            )

        if args.save_logs:
            pd.DataFrame.from_dict(logs).to_csv(
                os.path.join(fold_outdir, "logs.csv"), index=False
            )
            fold_results = {
                "Test Loss": test_loss,
                "Best Test Accuracy": best_test_acc,
                "Test AUC": test_result[0],
                "Test Sensitivity": test_result[-1],
                "Test Specificity": test_result[-2],
                "macro F1": test_result[-4],
                "macro recall": test_result[-5],
                "macro precision": test_result[-6],
                "best_epoch": best_epoch,
                "total_time": total_time,
            }
            pd.DataFrame.from_dict(fold_results, orient="index").to_csv(
                os.path.join(fold_outdir, "results.csv"),
                header=["value"],
                index_label="name",
            )
            torch.save(
                {"args": args, "state_dict": best_model},
                os.path.join(fold_outdir, "model.pth"),
            )

        acc_list.append(best_test_acc)
        auc_list.append(test_result[0])
        sen_list.append(test_result[-1])
        spec_list.append(test_result[-2])
        rec_list.append(test_result[-5])
        pre_list.append(test_result[-6])
        f1_list.append(test_result[-4])

    results = [
        f"{np.mean(acc_list) * 100:.2f}",
        f"{np.std(acc_list) * 100:.2f}",
        f"{np.mean(auc_list) * 100:.2f}",
        f"{np.std(auc_list) * 100:.2f}",
        f"{np.mean(sen_list) * 100:.2f}",
        f"{np.std(sen_list) * 100:.2f}",
        f"{np.mean(spec_list) * 100:.2f}",
        f"{np.std(spec_list) * 100:.2f}",
    ]

    print(acc_list)
    print(f"test acc mean {np.mean(acc_list) * 100:.2f} std {np.std(acc_list) * 100:.2f}")
    print(f"test auc mean {np.mean(auc_list) * 100:.2f} std {np.std(auc_list) * 100:.2f}")
    print(f"test sensitivity mean {np.mean(sen_list) * 100:.2f} std {np.std(sen_list) * 100:.2f}")
    print(f"test specificity mean {np.mean(spec_list) * 100:.2f} std {np.std(spec_list) * 100:.2f}")
    print(f"test recall mean {np.mean(rec_list) * 100:.2f} std {np.std(rec_list) * 100:.2f}")
    print(f"test precision mean {np.mean(pre_list) * 100:.2f} std {np.std(pre_list) * 100:.2f}")
    print(f"test f1_macro mean {np.mean(f1_list) * 100:.2f} std {np.std(f1_list) * 100:.2f}")

    if save_dir:
        loss_df = pd.DataFrame(all_loss_records)
        loss_df.to_csv(os.path.join(save_dir, "loss_history.csv"), index=False)

        metric_cols = [
            "train_loss",
            "train_ce_loss",
            "train_hier_loss",
            "train_acc",
            "test_loss",
            "test_ce_loss",
            "test_hier_loss",
            "test_acc",
            "test_auc",
        ]
        summary_df = loss_df.groupby("epoch")[metric_cols].agg(["mean", "std"])
        summary_df.columns = [f"{col}_{stat}" for col, stat in summary_df.columns]
        summary_df.reset_index().to_csv(
            os.path.join(save_dir, "loss_mean_std.csv"), index=False
        )

        txt_path = os.path.join(save_dir, "results_summary.txt")
        acc_mean, acc_std, auc_mean, auc_std, sen_mean, sen_std, spe_mean, spe_std = results
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(txt_path, "a", encoding="utf-8") as f:
            f.write(
                f"[{timestamp}] dataset={args.dataset}, seed={args.seed}, "
                f"kfold={args.Kfold}, epochs={args.epochs}, lr={args.lr}, "
                f"bottlenecks={args.MSB_num_bottlenecks}, curv_init={args.curv_init}, "
                f"entail=({args.entail_weight}, {args.entail_weight_1}), "
                f"weight_att={args.weight_att}\n"
            )
            f.write(f"    acc: {acc_mean} ± {acc_std}\n")
            f.write(f"    auc: {auc_mean} ± {auc_std}\n")
            f.write(f"    sen: {sen_mean} ± {sen_std}\n")
            f.write(f"    spe: {spe_mean} ± {spe_std}\n")
            f.write("----------------------------------------\n\n")

    return results


if __name__ == "__main__":
    main()
