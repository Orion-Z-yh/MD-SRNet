from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.constraints import max_norm
from tensorflow.keras.layers import (
    Activation,
    AveragePooling2D,
    BatchNormalization,
    Conv2D,
    Dense,
    DepthwiseConv2D,
    Dropout,
    Flatten,
    Input,
    SeparableConv2D,
    SpatialDropout2D,
)
from tensorflow.keras.models import Model


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SEED_MAT = PROJECT_DIR / "data" / "processed" / "seed_eegnet_first50s_10s_pretrain.mat"
DEFAULT_SEED_INFO = PROJECT_DIR / "data" / "processed" / "seed_info_first50s_10s_pretrain.csv"
DEFAULT_TRAIN_MAT = PROJECT_DIR / "data" / "processed" / "train_eegnet_10s_folds.mat"
DEFAULT_TRAIN_INFO = PROJECT_DIR / "data" / "processed" / "train_info_folds.csv"
DEFAULT_OUTPUT_ROOT = PROJECT_DIR / "outputs" / "seed_pretrain_first50s_10s_eegnet"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pretrain EEGNet on SEED and fine-tune/evaluate on the competition 10s folds."
    )
    parser.add_argument("--seed-mat", type=Path, default=DEFAULT_SEED_MAT)
    parser.add_argument("--seed-info", type=Path, default=DEFAULT_SEED_INFO)
    parser.add_argument("--train-mat", type=Path, default=DEFAULT_TRAIN_MAT)
    parser.add_argument("--train-info", type=Path, default=DEFAULT_TRAIN_INFO)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--chans", type=int, default=30)
    parser.add_argument("--samples", type=int, default=2500)
    parser.add_argument("--seed-val-fold", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--pretrain-epochs", type=int, default=80)
    parser.add_argument("--pretrain-patience", type=int, default=15)
    parser.add_argument("--finetune-epochs", type=int, default=140)
    parser.add_argument("--finetune-patience", type=int, default=25)
    parser.add_argument("--freeze-epochs", type=int, default=3)
    parser.add_argument("--pretrain-lr", type=float, default=1e-3)
    parser.add_argument("--finetune-lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--dropout-rate", type=float, default=0.25)
    parser.add_argument("--kern-length", type=int, default=125)
    parser.add_argument("--f1", type=int, default=8)
    parser.add_argument("--d", type=int, default=2)
    parser.add_argument("--f2", type=int, default=16)
    parser.add_argument("--norm-rate", type=float, default=0.25)
    parser.add_argument(
        "--ranking-loss-weight",
        type=float,
        default=0.0,
        help="Optional subject-level pairwise ranking loss weight for fine-tuning only.",
    )
    parser.add_argument("--ranking-tau", type=float, default=1.0)
    parser.add_argument("--random-state", type=int, default=2026)
    parser.add_argument("--skip-pretrain", action="store_true")
    parser.add_argument("--pretrained-model", type=Path, default=None)
    parser.add_argument("--random-init-baseline", action="store_true")
    parser.add_argument("--smoke-test", action="store_true", help="Run only one short epoch for environment testing.")
    parser.add_argument("--require-gpu", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--show-summary", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def configure_gpu(require_gpu: bool) -> None:
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    print(f"TensorFlow: {tf.__version__}")
    print(f"GPUs: {gpus}")
    if require_gpu and not gpus:
        raise RuntimeError(
            "TensorFlow did not detect a GPU. Activate the WSL TensorFlow environment through "
            "scripts/run_wsl_tf_gpu.sh, or pass --no-require-gpu only for CPU debugging."
        )


def eegnet(
    nb_classes: int,
    chans: int,
    samples: int,
    dropout_rate: float,
    kern_length: int,
    f1: int,
    d: int,
    f2: int,
    norm_rate: float,
    dropout_type: str = "Dropout",
) -> Model:
    if dropout_type == "SpatialDropout2D":
        dropout_layer = SpatialDropout2D
    elif dropout_type == "Dropout":
        dropout_layer = Dropout
    else:
        raise ValueError("dropout_type must be Dropout or SpatialDropout2D.")

    input1 = Input(shape=(chans, samples, 1), name="input")

    block1 = Conv2D(
        f1,
        (1, kern_length),
        padding="same",
        use_bias=False,
        name="temporal_conv",
    )(input1)
    block1 = BatchNormalization(name="bn_temporal")(block1)

    block1 = DepthwiseConv2D(
        (chans, 1),
        use_bias=False,
        depth_multiplier=d,
        depthwise_constraint=max_norm(1.0),
        name="spatial_depthwise",
    )(block1)
    block1 = BatchNormalization(name="bn_spatial")(block1)
    block1 = Activation("elu", name="elu_spatial")(block1)
    block1 = AveragePooling2D((1, 4), name="pool_spatial")(block1)
    block1 = dropout_layer(dropout_rate, name="dropout_spatial")(block1)

    block2 = SeparableConv2D(
        f2,
        (1, 16),
        use_bias=False,
        padding="same",
        name="separable_conv",
    )(block1)
    block2 = BatchNormalization(name="bn_separable")(block2)
    block2 = Activation("elu", name="elu_separable")(block2)
    block2 = AveragePooling2D((1, 8), name="pool_separable")(block2)
    block2 = dropout_layer(dropout_rate, name="dropout_separable")(block2)

    flatten = Flatten(name="flatten")(block2)
    dense = Dense(nb_classes, name="dense", kernel_constraint=max_norm(norm_rate))(flatten)
    softmax = Activation("softmax", name="softmax")(dense)
    return Model(inputs=input1, outputs=softmax)


def compile_model(model: Model, lr: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="acc")],
    )


def ranking_loss_tf(prob: tf.Tensor, labels: tf.Tensor, subjects: tf.Tensor, tau: float) -> tf.Tensor:
    if tau <= 0:
        raise ValueError("--ranking-tau must be > 0.")
    prob = tf.clip_by_value(prob, 1e-6, 1.0 - 1e-6)
    scores = tf.math.log(prob[:, 1]) - tf.math.log(prob[:, 0])
    labels = tf.cast(labels, tf.int64)
    subjects = tf.cast(subjects, tf.int64)

    same_subject = tf.equal(tf.expand_dims(subjects, 1), tf.expand_dims(subjects, 0))
    pos_to_neg = tf.logical_and(tf.equal(tf.expand_dims(labels, 1), 1), tf.equal(tf.expand_dims(labels, 0), 0))
    pair_mask = tf.logical_and(same_subject, pos_to_neg)
    pair_count = tf.reduce_sum(tf.cast(pair_mask, prob.dtype))

    score_diff = (tf.expand_dims(scores, 1) - tf.expand_dims(scores, 0)) / float(tau)
    pair_losses = tf.nn.softplus(-score_diff)
    masked_loss = tf.reduce_sum(tf.where(pair_mask, pair_losses, tf.zeros_like(pair_losses)))
    return tf.math.divide_no_nan(masked_loss, pair_count)


def manual_rank_finetune(
    model: Model,
    args: argparse.Namespace,
    x_train: np.ndarray,
    y_train: np.ndarray,
    subject_codes: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    info_val: pd.DataFrame,
    best_model_path: Path,
) -> pd.DataFrame:
    optimizer = tf.keras.optimizers.Adam(learning_rate=args.finetune_lr)
    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train.astype("int64"), subject_codes.astype("int64")))
        .shuffle(buffer_size=len(x_train), seed=args.random_state, reshuffle_each_iteration=True)
        .batch(args.batch_size)
    )
    ce_fn = tf.keras.losses.SparseCategoricalCrossentropy()
    best_val_loss = float("inf")
    best_weights = None
    wait = 0
    lr_wait = 0
    history_rows = []

    for epoch in range(1, args.finetune_epochs + 1):
        batch_losses = []
        batch_ce = []
        batch_rank = []
        for xb, yb, sb in train_ds:
            with tf.GradientTape() as tape:
                prob = model(xb, training=True)
                ce_loss = ce_fn(yb, prob)
                rank_loss = ranking_loss_tf(prob, yb, sb, args.ranking_tau)
                loss = ce_loss + float(args.ranking_loss_weight) * rank_loss
            grads = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            batch_losses.append(float(loss.numpy()))
            batch_ce.append(float(ce_loss.numpy()))
            batch_rank.append(float(rank_loss.numpy()))

        val_prob = model(x_val, training=False).numpy()
        val_loss = float(ce_fn(y_val, val_prob).numpy())
        metrics, _, _ = evaluate_predictions(info_val=info_val, y_val=y_val, prob_val=val_prob)
        history_rows.append(
            {
                "epoch": epoch,
                "loss": float(np.mean(batch_losses)),
                "ce_loss": float(np.mean(batch_ce)),
                "ranking_loss": float(np.mean(batch_rank)),
                "val_loss": val_loss,
                "val_acc": metrics["window_acc"],
                "val_auc": metrics["window_auc"],
                "val_top4_acc": metrics["acc_top4"],
                "learning_rate": float(optimizer.learning_rate.numpy()),
            }
        )
        print(
            f"Epoch {epoch:03d}: loss={np.mean(batch_losses):.4f} "
            f"ce={np.mean(batch_ce):.4f} rank={np.mean(batch_rank):.4f} "
            f"val_loss={val_loss:.4f} val_auc={metrics['window_auc']:.4f} "
            f"val_top4={metrics['acc_top4']:.4f}"
        )

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_weights = model.get_weights()
            model.save(best_model_path)
            wait = 0
            lr_wait = 0
        else:
            wait += 1
            lr_wait += 1

        if lr_wait >= max(5, args.finetune_patience // 3):
            current_lr = float(optimizer.learning_rate.numpy())
            new_lr = max(args.min_lr, current_lr * 0.5)
            optimizer.learning_rate.assign(new_lr)
            lr_wait = 0
            print(f"Reduced learning rate to {new_lr:g}")

        if wait >= args.finetune_patience:
            print(f"Early stopping at epoch {epoch}; best val_loss={best_val_loss:.4f}")
            break

    if best_weights is not None:
        model.set_weights(best_weights)
    model.save(best_model_path)
    return pd.DataFrame(history_rows)


def load_x_from_mat(mat_file: Path, n_rows: int, chans: int, samples: int) -> np.ndarray:
    with h5py.File(mat_file, "r") as f:
        dataset = f["X"]
        shape = tuple(dataset.shape)
        dims = list(shape)
        sample_axis = dims.index(n_rows)
        chan_axis = dims.index(chans)
        time_axis = dims.index(samples)
        one_axes = [idx for idx, dim in enumerate(dims) if dim == 1]
        if len(one_axes) != 1:
            raise ValueError(f"Cannot identify singleton feature axis from X shape {shape}.")
        feature_axis = one_axes[0]
        raw = np.asarray(dataset, dtype=np.float32)

    x = np.transpose(raw, [sample_axis, chan_axis, time_axis, feature_axis])
    print(f"Loaded {mat_file}: raw X={shape}, converted X={x.shape}")
    return x.astype(np.float32, copy=False)


def apply_top4_per_subject(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["pred_top4"] = 0
    for _, part in out.groupby("subject_id"):
        top_idx = part.sort_values("prob_pos", ascending=False).head(4).index
        out.loc[top_idx, "pred_top4"] = 1
    return out


def evaluate_predictions(info_val: pd.DataFrame, y_val: np.ndarray, prob_val: np.ndarray) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    prob_pos = prob_val[:, 1]
    pred_val = np.argmax(prob_val, axis=1)

    val_result = info_val.copy()
    val_result["prob_pos"] = prob_pos
    val_result["pred"] = pred_val

    trial_result = (
        val_result.groupby(["subject_id", "trial_id"], as_index=False)
        .agg(
            Y=("Y", "first"),
            prob_pos=("prob_pos", "mean"),
            clinical_group=("clinical_group", "first"),
        )
    )
    trial_result["pred_05"] = (trial_result["prob_pos"] >= 0.5).astype(int)
    trial_top4 = apply_top4_per_subject(trial_result)

    metrics = {
        "window_acc": accuracy_score(y_val, pred_val),
        "window_bacc": balanced_accuracy_score(y_val, pred_val),
        "window_auc": roc_auc_score(y_val, prob_pos),
        "acc_05": accuracy_score(trial_result["Y"], trial_result["pred_05"]),
        "bacc_05": balanced_accuracy_score(trial_result["Y"], trial_result["pred_05"]),
        "auc": roc_auc_score(trial_result["Y"], trial_result["prob_pos"]),
        "acc_top4": accuracy_score(trial_top4["Y"], trial_top4["pred_top4"]),
        "bacc_top4": balanced_accuracy_score(trial_top4["Y"], trial_top4["pred_top4"]),
    }
    return metrics, val_result, trial_top4


def build_model(args: argparse.Namespace) -> Model:
    return eegnet(
        nb_classes=2,
        chans=args.chans,
        samples=args.samples,
        dropout_rate=args.dropout_rate,
        kern_length=args.kern_length,
        f1=args.f1,
        d=args.d,
        f2=args.f2,
        norm_rate=args.norm_rate,
    )


def pretrain_seed(args: argparse.Namespace, x_seed: np.ndarray, seed_info: pd.DataFrame, y_seed: np.ndarray) -> Path:
    pretrain_dir = args.output_root / "pretrain"
    pretrain_dir.mkdir(parents=True, exist_ok=True)
    model_path = pretrain_dir / "best_seed_pretrained_eegnet.keras"

    train_mask = seed_info["fold"].to_numpy() != args.seed_val_fold
    val_mask = seed_info["fold"].to_numpy() == args.seed_val_fold
    print(f"SEED pretrain rows: train={int(train_mask.sum())}, val={int(val_mask.sum())}")

    model = build_model(args)
    compile_model(model, args.pretrain_lr)
    if args.show_summary:
        model.summary()

    callbacks = [
        ModelCheckpoint(str(model_path), monitor="val_loss", save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=args.pretrain_patience, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(3, args.pretrain_patience // 3), min_lr=args.min_lr, verbose=1),
    ]
    history = model.fit(
        x_seed[train_mask],
        y_seed[train_mask],
        validation_data=(x_seed[val_mask], y_seed[val_mask]),
        batch_size=args.batch_size,
        epochs=args.pretrain_epochs,
        callbacks=callbacks,
        verbose=2,
    )
    model.save(model_path)

    prob = model.predict(x_seed[val_mask], batch_size=args.batch_size, verbose=0)
    pred = np.argmax(prob, axis=1)
    seed_metrics = {
        "seed_val_fold": args.seed_val_fold,
        "acc": accuracy_score(y_seed[val_mask], pred),
        "bacc": balanced_accuracy_score(y_seed[val_mask], pred),
        "auc": roc_auc_score(y_seed[val_mask], prob[:, 1]),
        "epochs": len(history.history["loss"]),
    }
    pd.DataFrame(history.history).to_csv(pretrain_dir / "history.csv", index=False)
    (pretrain_dir / "metrics.json").write_text(json.dumps(seed_metrics, indent=2), encoding="utf-8")
    print(f"SEED pretrain metrics: {seed_metrics}")
    print(f"Saved pretrained model: {model_path}")
    return model_path


def set_frozen_backbone(model: Model, frozen: bool) -> None:
    for layer in model.layers:
        layer.trainable = True
    if frozen:
        for layer in model.layers:
            if layer.name not in {"dense", "softmax"}:
                layer.trainable = False


def fine_tune_fold(
    args: argparse.Namespace,
    fold: int,
    pretrained_model: Model | None,
    x_train_all: np.ndarray,
    train_info: pd.DataFrame,
    y_train_all: np.ndarray,
) -> dict[str, float]:
    fold_dir = args.output_root / f"fold{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = fold_dir / "best_finetuned_eegnet.keras"

    train_mask = train_info["fold"].to_numpy() != fold
    val_mask = train_info["fold"].to_numpy() == fold
    info_val = train_info.loc[val_mask].reset_index(drop=True)
    train_subject_codes = pd.factorize(train_info.loc[train_mask, "subject_id"], sort=True)[0].astype(np.int64)

    model = build_model(args)
    if pretrained_model is not None:
        model.set_weights(pretrained_model.get_weights())
    elif args.freeze_epochs > 0:
        raise ValueError("Frozen warmup is only valid when a pretrained model is provided.")

    if args.freeze_epochs > 0:
        print(f"Fold {fold}: frozen warmup for {args.freeze_epochs} epochs")
        set_frozen_backbone(model, frozen=True)
        compile_model(model, args.finetune_lr)
        model.fit(
            x_train_all[train_mask],
            y_train_all[train_mask],
            validation_data=(x_train_all[val_mask], y_train_all[val_mask]),
            batch_size=args.batch_size,
            epochs=args.freeze_epochs,
            verbose=2,
        )

    set_frozen_backbone(model, frozen=False)
    if args.ranking_loss_weight > 0:
        history_df = manual_rank_finetune(
            model=model,
            args=args,
            x_train=x_train_all[train_mask],
            y_train=y_train_all[train_mask],
            subject_codes=train_subject_codes,
            x_val=x_train_all[val_mask],
            y_val=y_train_all[val_mask],
            info_val=info_val,
            best_model_path=best_model_path,
        )
    else:
        compile_model(model, args.finetune_lr)
        callbacks = [
            ModelCheckpoint(str(best_model_path), monitor="val_loss", save_best_only=True, verbose=1),
            EarlyStopping(monitor="val_loss", patience=args.finetune_patience, restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(5, args.finetune_patience // 3), min_lr=args.min_lr, verbose=1),
        ]
        history = model.fit(
            x_train_all[train_mask],
            y_train_all[train_mask],
            validation_data=(x_train_all[val_mask], y_train_all[val_mask]),
            batch_size=args.batch_size,
            epochs=args.finetune_epochs,
            callbacks=callbacks,
            verbose=2,
        )
        history_df = pd.DataFrame(history.history)
    history_df.to_csv(fold_dir / "history.csv", index=False)

    prob = model.predict(x_train_all[val_mask], batch_size=args.batch_size, verbose=0)
    metrics, val_result, trial_result = evaluate_predictions(
        info_val=info_val,
        y_val=y_train_all[val_mask],
        prob_val=prob,
    )
    metrics["fold"] = fold
    metrics["epochs"] = len(history_df)

    val_result.to_csv(fold_dir / "val_window_predictions.csv", index=False, encoding="utf-8-sig")
    trial_result.to_csv(fold_dir / "val_trial_predictions.csv", index=False, encoding="utf-8-sig")
    (fold_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Fold {fold} metrics: {metrics}")
    return metrics


def main() -> None:
    args = parse_args()
    if args.ranking_loss_weight < 0:
        raise ValueError("--ranking-loss-weight must be >= 0.")
    if args.ranking_tau <= 0:
        raise ValueError("--ranking-tau must be > 0.")
    if args.smoke_test:
        args.pretrain_epochs = 1
        args.finetune_epochs = 1
        args.freeze_epochs = 0
        args.folds = [args.folds[0]]

    set_seed(args.random_state)
    configure_gpu(require_gpu=args.require_gpu)
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "config.json").write_text(
        json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2),
        encoding="utf-8",
    )

    train_info = pd.read_csv(args.train_info)
    y_train_all = train_info["Y"].to_numpy(dtype=np.int64)
    x_train_all = load_x_from_mat(args.train_mat, n_rows=len(train_info), chans=args.chans, samples=args.samples)

    if args.random_init_baseline:
        pretrain_model_path = None
    elif args.skip_pretrain:
        if args.pretrained_model is None:
            raise ValueError("--skip-pretrain requires --pretrained-model.")
        pretrain_model_path = args.pretrained_model
    elif args.pretrained_model is not None and args.pretrained_model.exists():
        pretrain_model_path = args.pretrained_model
        print(f"Using existing pretrained model: {pretrain_model_path}")
    else:
        seed_info = pd.read_csv(args.seed_info)
        y_seed = seed_info["Y"].to_numpy(dtype=np.int64)
        x_seed = load_x_from_mat(args.seed_mat, n_rows=len(seed_info), chans=args.chans, samples=args.samples)
        pretrain_model_path = pretrain_seed(args, x_seed=x_seed, seed_info=seed_info, y_seed=y_seed)

    pretrained_model = tf.keras.models.load_model(pretrain_model_path) if pretrain_model_path is not None else None

    fold_metrics = []
    for fold in args.folds:
        fold_metrics.append(
            fine_tune_fold(
                args=args,
                fold=fold,
                pretrained_model=pretrained_model,
                x_train_all=x_train_all,
                train_info=train_info,
                y_train_all=y_train_all,
            )
        )

    summary = pd.DataFrame(fold_metrics).sort_values("fold")
    summary.to_csv(args.output_root / "finetune_fold_summary.csv", index=False, encoding="utf-8-sig")

    all_trials = []
    for fold in args.folds:
        path = args.output_root / f"fold{fold}" / "val_trial_predictions.csv"
        if path.exists():
            df = pd.read_csv(path)
            df.insert(0, "fold", fold)
            all_trials.append(df)
    if all_trials:
        pd.concat(all_trials, ignore_index=True).to_csv(
            args.output_root / "finetune_all_trial_predictions.csv",
            index=False,
            encoding="utf-8-sig",
        )

    means = summary.drop(columns=["fold"]).mean(numeric_only=True)
    stds = summary.drop(columns=["fold"]).std(numeric_only=True)
    print("\n===== Fine-tune summary =====")
    print(summary.to_string(index=False))
    print("\nMean:")
    print(means.to_string())
    print("\nStd:")
    print(stds.to_string())


if __name__ == "__main__":
    main()
