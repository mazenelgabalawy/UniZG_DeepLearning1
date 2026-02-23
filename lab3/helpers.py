import os
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def save_metrics_to_csv(run, epoch, split,loss, accuracy, f1_score, confusion_matrix, filepath):
    
    file_exists = os.path.isfile(filepath)
    
    if split == 'train':
        row = {
            'run': run,
            'epoch': epoch,
            'split': split,
            'loss': loss,
            'accuracy': accuracy,
            'f1_score': "--",
            'tp': "--",
            'tn': "--",
            'fp': "--",
            'fn': "--"
        }
    elif split == 'blank':
        row = {
            'run': '--',
            'epoch': '--',
            'split': '--',
            'loss': "--",
            'accuracy': "--",
            'f1_score': "--",
            'tp': "--",
            'tn': "--",
            'fp': "--",
            'fn': "--"
        }
    else:
        row = {
            'run': run,
            'epoch': epoch,
            'split': split,
            'loss': loss,
            'accuracy': accuracy,
            'f1_score': f1_score,
            'tp': confusion_matrix[0][0].item(),
            'tn': confusion_matrix[1][1].item(),
            'fp': confusion_matrix[0][1].item(),
            'fn': confusion_matrix[1][0].item()
        }
    
    with open(filepath, mode='a', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
        
def save_metrics_to_csv_extended(
    *, run, epoch, split, loss, accuracy, f1_score, confusion_matrix, filepath,
    model_type=None, seed=None,
    max_size_text=None, min_freq_text=None,
    embedding_dim=None, use_pretrained_embeddings=None, freeze_embeddings=None,
    lr=None, batch_size=None, grad_clip=None, optimizer=None, epochs=None,
    rnn_type=None, hidden_size=None, num_layers=None, dropout=None, bidirectional=None,
    baseline_hidden_dim=None, baseline_output_dim=None,
    notes=None
):

    fieldnames = [
        "run","model_type","seed","epoch","split",
        "loss","accuracy","f1_score","tp","tn","fp","fn",
        "max_size_text","min_freq_text",
        "embedding_dim","use_pretrained_embeddings","freeze_embeddings",
        "lr","batch_size","grad_clip","optimizer","epochs",
        "rnn_type","hidden_size","num_layers","dropout","bidirectional",
        "baseline_hidden_dim","baseline_output_dim",
        "notes"
    ]

    file_exists = os.path.isfile(filepath)

    tp = tn = fp = fn = "--"
    if split not in ("train", "blank") and confusion_matrix is not None:
        tp = confusion_matrix[0][0].item()
        tn = confusion_matrix[1][1].item()
        fp = confusion_matrix[0][1].item()
        fn = confusion_matrix[1][0].item()

    row = {
        "run": run, "model_type": model_type, "seed": seed,
        "epoch": epoch, "split": split,
        "loss": loss, "accuracy": accuracy,
        "f1_score": "--" if split in ("train","blank") else f1_score,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "max_size_text": max_size_text, "min_freq_text": min_freq_text,
        "embedding_dim": embedding_dim,
        "use_pretrained_embeddings": use_pretrained_embeddings,
        "freeze_embeddings": freeze_embeddings,
        "lr": lr, "batch_size": batch_size, "grad_clip": grad_clip,
        "optimizer": optimizer, "epochs": epochs,
        "rnn_type": rnn_type, "hidden_size": hidden_size,
        "num_layers": num_layers, "dropout": dropout,
        "bidirectional": bidirectional,
        "baseline_hidden_dim": baseline_hidden_dim,
        "baseline_output_dim": baseline_output_dim,
        "notes": notes
    }

    with open(filepath, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def summarize_metrics_from_csv(
    csv_path, split="test", group_by=("model_type",),
    filters=None, precision=3, show_rows=True
):

    with open(csv_path, "r", encoding="utf-8") as f:
        first_line = f.readline()
    skiprows = 1 if first_line.lower().startswith("fixed hyperparameters") else 0

    df = pd.read_csv(csv_path, skiprows=skiprows)
    df["split"] = df["split"].astype(str).str.strip().str.lower()
    df = df[df["split"] == split.lower()]
    if df.empty:
        raise ValueError(f"No rows found for split='{split}'")

    if "model_type" not in df.columns:
        df["model_type"] = df["run"].astype(str).str.split("_").str[0]

    if filters:
        for col, cond in filters.items():
            s = df[col]
            if isinstance(cond, bool):
                ss = s.astype(str).str.lower()
                df = df[ss.isin(["true","1","yes"] if cond else ["false","0","no"])]
            elif callable(cond):
                df = df[cond(s)]
            elif isinstance(cond, (list,tuple,set)):
                df = df[s.isin(cond)]
            else:
                df = df[s == cond]
        if df.empty:
            raise ValueError("No rows left after applying filters")

    for m in ("accuracy","loss","f1_score"):
        if m in df.columns:
            df[m] = pd.to_numeric(df[m], errors="coerce")

    agg = df.groupby(list(group_by)).agg(
        n=("accuracy", lambda x: int(x.notna().sum())),
        acc_mean=("accuracy","mean"),
        acc_std=("accuracy", lambda x: float(np.nanstd(x, ddof=1)) if x.notna().sum()>1 else 0.0),
        loss_mean=("loss","mean"),
        loss_std=("loss", lambda x: float(np.nanstd(x, ddof=1)) if x.notna().sum()>1 else 0.0),
        f1_mean=("f1_score","mean"),
        f1_std=("f1_score", lambda x: float(np.nanstd(x, ddof=1)) if x.notna().sum()>1 else 0.0),
    ).reset_index()

    fmt = lambda m,s: "--" if pd.isna(m) else f"{m:.{precision}f} ± {s:.{precision}f}"
    agg["Accuracy"] = [fmt(m,s) for m,s in zip(agg.acc_mean, agg.acc_std)]
    agg["Loss"]     = [fmt(m,s) for m,s in zip(agg.loss_mean, agg.loss_std)]
    agg["F1"]       = [fmt(m,s) for m,s in zip(agg.f1_mean, agg.f1_std)]

    out = agg[list(group_by)+["n","Accuracy","Loss","F1"]].sort_values(list(group_by))
    if show_rows:
        display(out)
    return out


def plot_metrics_grid_from_csv(
    csv_path, metric="loss",
    facet_by="lr",
    group_by=("model_type",),
    filters=None,
    agg="mean",
    only_splits=("train", "valid"),
    drop_final=True,
    ncols=3,
    figsize_per_ax=(5, 3.5),
    sharey=True,
    title=None,
    include_std=False,
):
    """
    Faceted grid of train vs valid curves across epochs.

    - One subplot per unique value of `facet_by` (e.g. each lr).
    - Within each subplot, draws curves for each `group_by` (e.g. Baseline vs LSTM),
      for both splits: train and valid.

    If include_std=True, plots ±1 std shaded region across seeds.
    """

    if filters is None:
        filters = {}

    df = pd.read_csv(csv_path, engine="python")

    # Normalize split
    df["split"] = df["split"].astype(str).str.strip().str.lower()
    df = df[df["split"].isin([s.lower() for s in only_splits])].copy()

    # Epoch handling
    df["epoch_str"] = df["epoch"].astype(str).str.strip().str.lower()
    if drop_final:
        df = df[df["epoch_str"] != "final"].copy()

    df["epoch_num"] = pd.to_numeric(df["epoch_str"], errors="coerce")
    df = df.dropna(subset=["epoch_num"]).copy()
    df["epoch_num"] = df["epoch_num"].astype(int)

    # Apply filters
    for k, v in filters.items():
        if k not in df.columns:
            raise KeyError(f"Filter column '{k}' not in CSV.")
        if isinstance(v, (list, tuple, set)):
            df = df[df[k].isin(v)]
        else:
            df = df[df[k] == v]

    if df.empty:
        raise ValueError("No rows left after applying filters.")

    # Ensure metric numeric
    df[metric] = pd.to_numeric(df[metric], errors="coerce")
    df = df.dropna(subset=[metric]).copy()

    if df.empty:
        raise ValueError(f"No numeric values for metric '{metric}'.")

    # Aggregation function
    agg_fn = np.mean if agg == "mean" else np.median

    facet_vals = sorted(df[facet_by].dropna().unique())
    n = len(facet_vals)
    nrows = int(np.ceil(n / ncols))

    fig_w = figsize_per_ax[0] * ncols
    fig_h = figsize_per_ax[1] * nrows
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), sharey=sharey)
    axes = np.array(axes).reshape(-1)

    group_cols = [facet_by] + list(group_by) + ["split", "epoch_num"]

    # ---- Mean aggregation (always used) ----
    mean_df = (
        df.groupby(group_cols)[metric]
          .apply(agg_fn)
          .rename("metric_mean")
          .reset_index()
    )

    # ---- Std aggregation (only if requested) ----
    if include_std:
        std_df = (
            df.groupby(group_cols)[metric]
              .std(ddof=1)
              .rename("metric_std")
              .reset_index()
        )
        plot_df = pd.merge(mean_df, std_df, on=group_cols, how="left")
        plot_df["metric_std"] = plot_df["metric_std"].fillna(0.0)
    else:
        plot_df = mean_df

    # ---- Plotting ----
    for i, fv in enumerate(facet_vals):
        ax = axes[i]
        sdf = plot_df[plot_df[facet_by] == fv].copy()

        for gvals, gdf in sdf.groupby(list(group_by) + ["split"]):
            *gkey, split = gvals
            gdf = gdf.sort_values("epoch_num")

            if len(group_by) == 1:
                group_label = f"{gkey[0]}"
            else:
                group_label = ", ".join(
                    f"{col}={val}" for col, val in zip(group_by, gkey)
                )

            label = f"{group_label} | {split}"

            x = gdf["epoch_num"].values
            y = gdf["metric_mean"].values

            ax.plot(x, y, marker="o", label=label)

            if include_std:
                y_std = gdf["metric_std"].values
                ax.fill_between(
                    x, y - y_std, y + y_std,
                    alpha=0.2
                )

        ax.set_title(f"{facet_by} = {fv}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric)
        ax.grid(True)

        if i == 0:
            ax.legend(fontsize=8)
        else:
            ax.legend().remove()

    # Remove unused axes
    for j in range(n, len(axes)):
        fig.delaxes(axes[j])

    if title:
        fig.suptitle(title, y=1.02)

    fig.tight_layout()
    plt.show()
