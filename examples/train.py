import gc
import logging
import os
from pathlib import Path

import numpy as np
import torch
from Levenshtein import distance
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from rouge_score import rouge_scorer
from sklearn.metrics import accuracy_score
from torch import nn

from dataset import (
    BYTE_BOS_ID,
    BYTE_EOS_ID,
    BYTE_PAD_ID,
    BYTE_VOCAB_SIZE,
    decode_bytes,
    load_blt_data,
    load_data,
)
from models.blt import BLT
from models.transformer import TransformerBase, TransformerGQA, TransformerRMS, TransformerRoPE
from utils import BPETokenizer


ROOT = Path(__file__).resolve().parent
SOURCE_PATH = ROOT.parent / "dataset/brown_cipher.txt"
TARGET_PATH = ROOT.parent / "dataset/brown_plain.txt"
OUTPUT_DIR = ROOT.parent / "outputs-extended-run"
LOG_DIR = OUTPUT_DIR / "logs"
TOKENIZER_PATH = OUTPUT_DIR / "tokenizer.json"
DATA_CACHE = OUTPUT_DIR / "data_c1.pt"
BLT_DATA_CACHE = OUTPUT_DIR / "data_c5.pt"

DEVICE = "cuda"
EPOCHS = 50
BATCH_SIZE = 8
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-2
SRC_LENGTH = 2048
TGT_LENGTH = 512
D_MODEL = 256
LAYERS = 3
HEADS = 8
D_FF = 512
DROPOUT = 0.1
VAL_SPLIT = 0.1
SEED = 42
USE_AMP = True
MAX_SAMPLES = None

USE_WANDB = True
WANDB_PROJECT = "anlp-assign-1-50epoch"
EVALUATE_EVERY = 5
EVALUATION_SAMPLES = 32
BERT_SCORE_MODEL = "distilbert-base-uncased"


def reconstruction_metrics(references, predictions, device):
    from bert_score import score as bert_score

    reference_bits = []
    prediction_bits = []

    for reference, prediction in zip(references, predictions):
        reference = np.unpackbits(np.frombuffer(reference.encode("utf-8"), dtype=np.uint8))
        prediction = np.unpackbits(np.frombuffer(prediction.encode("utf-8"), dtype=np.uint8))
        length = max(len(reference), len(prediction))
        reference_bits.extend(np.pad(reference, (0, length - len(reference)), constant_values=2))
        prediction_bits.extend(np.pad(prediction, (0, length - len(prediction)), constant_values=3))

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_scores = [
        scorer.score(reference, prediction)["rougeL"].fmeasure
        for reference, prediction in zip(references, predictions)
    ]
    bleu_references = [[reference.split()] for reference in references]
    bleu_predictions = [prediction.split() for prediction in predictions]
    _, _, bert_f1 = bert_score(
        predictions,
        references,
        model_type=BERT_SCORE_MODEL,
        device=device,
        verbose=False,
    )

    return {
        "bit_accuracy": accuracy_score(reference_bits, prediction_bits),
        "sequence_accuracy": accuracy_score(references, predictions),
        "levenshtein": float(np.mean([
            distance(reference, prediction)
            for reference, prediction in zip(references, predictions)
        ])),
        "bleu": corpus_bleu(
            bleu_references,
            bleu_predictions,
            smoothing_function=SmoothingFunction().method1,
        ),
        "rouge_l": float(np.mean(rouge_scores)),
        "bert_score": bert_f1.mean().item(),
    }


def make_masks(src_mask, decoder_ids, pad_id):
    src_mask = src_mask[:, None, None, :].bool()
    target_length = decoder_ids.shape[1]
    padding_mask = decoder_ids.ne(pad_id)[:, None, None, :]
    causal_mask = torch.tril(
        torch.ones(target_length, target_length, device=decoder_ids.device, dtype=torch.bool)
    )[None, None, :, :]
    return src_mask, padding_mask & causal_mask


def forward_batch(model, data, indices, pad_id, loss_fn, use_amp, token_free=False):
    src_ids = data["src_ids"].index_select(0, indices).long()
    src_attention = src_ids.ne(pad_id)
    target_ids = data["tgt_ids"].index_select(0, indices).long()
    decoder_ids = target_ids[:, :-1]
    labels = target_ids[:, 1:]
    src_mask, tgt_mask = make_masks(src_attention, decoder_ids, pad_id)

    with torch.amp.autocast(src_ids.device.type, enabled=use_amp):
        if token_free:
            patch_ids = data["src_patch_ids"].index_select(0, indices).long()
            logits = model(src_ids, patch_ids, decoder_ids, tgt_mask)
        else:
            logits = model(src_ids, decoder_ids, src_mask, tgt_mask)
        loss = loss_fn(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))

    valid = labels.ne(pad_id)
    correct = logits.argmax(dim=-1).eq(labels) & valid
    return loss, correct.sum(), valid.sum()


@torch.no_grad()
def validate(model, data, indices, pad_id, loss_fn, use_amp, token_free=False):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0

    for batch_indices in indices.split(BATCH_SIZE):
        loss, correct, tokens = forward_batch(
            model, data, batch_indices, pad_id, loss_fn, use_amp, token_free
        )
        token_count = tokens.item()
        total_loss += loss.item() * token_count
        total_correct += correct.item()
        total_tokens += token_count

    return total_loss / total_tokens, total_correct / total_tokens


@torch.no_grad()
def greedy_decode(model, src_ids, src_attention, tokenizer, use_amp):
    model.eval()
    src_mask = src_attention[:, None, None, :].bool()
    finished = torch.zeros(src_ids.shape[0], dtype=torch.bool, device=src_ids.device)
    decoder_ids = torch.full(
        (src_ids.shape[0], 1),
        tokenizer.bos_token_id,
        dtype=torch.long,
        device=src_ids.device,
    )

    with torch.amp.autocast(src_ids.device.type, enabled=use_amp):
        encoder_output = model.encode(src_ids, src_mask)
        for _ in range(TGT_LENGTH - 1):
            _, tgt_mask = make_masks(src_attention, decoder_ids, tokenizer.pad_token_id)
            decoder_output = model.decode(encoder_output, src_mask, decoder_ids, tgt_mask)
            next_token = model.projection(decoder_output[:, -1]).argmax(dim=-1)
            next_token = torch.where(
                finished,
                torch.full_like(next_token, tokenizer.pad_token_id),
                next_token,
            )
            decoder_ids = torch.cat([decoder_ids, next_token[:, None]], dim=1)
            finished |= next_token.eq(tokenizer.eos_token_id)
            if finished.all():
                break

    return decoder_ids


@torch.no_grad()
def greedy_decode_blt(model, src_ids, patch_ids, use_amp):
    model.eval()
    finished = torch.zeros(src_ids.shape[0], dtype=torch.bool, device=src_ids.device)
    decoder_ids = torch.full(
        (src_ids.shape[0], 1),
        BYTE_BOS_ID,
        dtype=torch.long,
        device=src_ids.device,
    )

    with torch.amp.autocast(src_ids.device.type, enabled=use_amp):
        encoder_output, src_mask = model.encode(src_ids, patch_ids)
        for _ in range(model.tgt_position.seq_len - 1):
            target_length = decoder_ids.shape[1]
            padding_mask = decoder_ids.ne(BYTE_PAD_ID)[:, None, None, :]
            causal_mask = torch.tril(
                torch.ones(
                    target_length,
                    target_length,
                    device=src_ids.device,
                    dtype=torch.bool,
                )
            )[None, None, :, :]
            decoder_output = model.decode(
                encoder_output,
                src_mask,
                decoder_ids,
                padding_mask & causal_mask,
            )
            next_token = model.projection(decoder_output[:, -1]).argmax(dim=-1)
            next_token = torch.where(
                finished,
                torch.full_like(next_token, BYTE_PAD_ID),
                next_token,
            )
            decoder_ids = torch.cat([decoder_ids, next_token[:, None]], dim=1)
            finished |= next_token.eq(BYTE_EOS_ID)
            if finished.all():
                break

    return decoder_ids


@torch.no_grad()
def evaluate_reconstruction(model, data, indices, tokenizer, use_amp, token_free=False):
    references = []
    predictions = []

    for batch_indices in indices.split(BATCH_SIZE):
        src_ids = data["src_ids"].index_select(0, batch_indices).long()
        target_ids = data["tgt_ids"].index_select(0, batch_indices).long()

        if token_free:
            patch_ids = data["src_patch_ids"].index_select(0, batch_indices).long()
            predicted_ids = greedy_decode_blt(model, src_ids, patch_ids, use_amp)
            references.extend(decode_bytes(row.tolist()) for row in target_ids)
            predictions.extend(decode_bytes(row.tolist()) for row in predicted_ids)
        else:
            src_attention = src_ids.ne(tokenizer.pad_token_id)
            predicted_ids = greedy_decode(model, src_ids, src_attention, tokenizer, use_amp)
            references.extend(tokenizer.decode(row.tolist()) for row in target_ids)
            predictions.extend(tokenizer.decode(row.tolist()) for row in predicted_ids)

    return reconstruction_metrics(references, predictions, str(data["src_ids"].device))


def config(run_name):
    return {
        "configuration": run_name,
        "token_free": run_name == "c5-BLT",
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "src_length": SRC_LENGTH,
        "tgt_length": TGT_LENGTH,
        "d_model": D_MODEL,
        "layers": LAYERS,
        "heads": HEADS,
        "d_ff": D_FF,
        "dropout": DROPOUT,
        "val_split": VAL_SPLIT,
        "seed": SEED,
        "amp": USE_AMP,
    }


def save_checkpoint(path, model, optimizer, epoch, val_loss, run_name):
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "val_loss": val_loss,
            "config": config(run_name),
        },
        path,
    )


def start_wandb(run_name='c1-base'):
    if not USE_WANDB:
        return None

    try:
        import wandb
    except ImportError as error:
        raise RuntimeError("Install wandb with: pip install wandb") from error

    return wandb.init(
        project=WANDB_PROJECT,
        name=run_name,
        config=config(run_name),
        dir=str(LOG_DIR),
    )


def setup_logging():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(LOG_DIR / "matplotlib"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.FileHandler(LOG_DIR / "training.log"),
            logging.StreamHandler(),
        ],
    )


def main(run_name, model_class, token_free=False):
    device = torch.device(DEVICE)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    if D_MODEL % HEADS != 0:
        raise ValueError("D_MODEL must be divisible by HEADS")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    setup_logging()
    logging.info("Starting sweep run %s", run_name)
    run = start_wandb(run_name)

    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)

    if token_free:
        tokenizer = None
        pad_id = BYTE_PAD_ID
        vocab_size = BYTE_VOCAB_SIZE
        logging.info("Loading grouped cipher bytes and entropy patches")
        data = load_blt_data(
            SOURCE_PATH,
            TARGET_PATH,
            BLT_DATA_CACHE,
            SRC_LENGTH,
            TGT_LENGTH,
            device,
            MAX_SAMPLES,
        )
    else:
        tokenizer = BPETokenizer.load(TOKENIZER_PATH)
        tokenizer.save(OUTPUT_DIR / "tokenizer.json")
        pad_id = tokenizer.pad_token_id
        vocab_size = tokenizer.vocab_size
        logging.info("Saved tokenizer to %s", OUTPUT_DIR / "tokenizer.json")
        logging.info("Loading cached data or tokenizing the dataset")
        data = load_data(
            tokenizer,
            SOURCE_PATH,
            TARGET_PATH,
            DATA_CACHE,
            SRC_LENGTH,
            TGT_LENGTH,
            device,
            MAX_SAMPLES,
        )

    sample_count = data["src_ids"].shape[0]
    if sample_count < 2:
        raise ValueError("At least two source-target pairs are required")

    indices = torch.randperm(sample_count, device=device)
    val_count = max(1, int(sample_count * VAL_SPLIT))
    val_indices = indices[:val_count]
    train_indices = indices[val_count:]
    evaluation_indices = val_indices[:EVALUATION_SAMPLES]

    model = model_class(
        vocab_size,
        SRC_LENGTH,
        TGT_LENGTH,
        D_MODEL,
        LAYERS,
        HEADS,
        D_FF,
        DROPOUT,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    loss_fn = nn.CrossEntropyLoss(ignore_index=pad_id)
    use_amp = device.type == "cuda" and USE_AMP
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_loss = float("inf")
    global_step = 0

    logging.info(
        "device=%s samples=%d train=%d val=%d",
        device,
        sample_count,
        len(train_indices),
        len(val_indices),
    )
    logging.info(
        "parameters=%s",
        f"{sum(parameter.numel() for parameter in model.parameters()):,}",
    )

    for epoch in range(1, EPOCHS + 1):
        model.train()
        shuffled = train_indices[torch.randperm(len(train_indices), device=device)]
        total_loss = 0.0
        total_correct = 0
        total_tokens = 0

        for batch_indices in shuffled.split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss, correct, tokens = forward_batch(
                model,
                data,
                batch_indices,
                pad_id,
                loss_fn,
                use_amp,
                token_free,
            )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            token_count = tokens.item()
            total_loss += loss.item() * token_count
            total_correct += correct.item()
            total_tokens += token_count
            global_step += 1

            if run is not None:
                accuracy_name = "train/byte_accuracy" if token_free else "train/token_accuracy"
                run.log(
                    {
                        "train/batch_loss": loss.item(),
                        accuracy_name: correct.item() / token_count,
                    },
                    step=global_step,
                )

        train_loss = total_loss / total_tokens
        train_accuracy = total_correct / total_tokens
        val_loss, val_accuracy = validate(
            model,
            data,
            val_indices,
            pad_id,
            loss_fn,
            use_amp,
            token_free,
        )

        save_checkpoint(
            OUTPUT_DIR / f"{run_name}_latest.pt",
            model,
            optimizer,
            epoch,
            val_loss,
            run_name,
        )
        if val_loss < best_loss:
            best_loss = val_loss
            save_checkpoint(
                OUTPUT_DIR / f"{run_name}_best.pt",
                model,
                optimizer,
                epoch,
                val_loss,
                run_name,
            )
            logging.info("Saved new best checkpoint at epoch %d", epoch)

        metrics = {
            "epoch": epoch,
            "train/loss": train_loss,
            "val/loss": val_loss,
        }
        if token_free:
            metrics["train/byte_accuracy"] = train_accuracy
            metrics["val/byte_accuracy"] = val_accuracy
        else:
            metrics["train/token_accuracy"] = train_accuracy
            metrics["val/token_accuracy"] = val_accuracy

        if epoch % EVALUATE_EVERY == 0 or epoch == EPOCHS:
            logging.info("Running greedy validation metrics for epoch %d", epoch)
            reconstruction = evaluate_reconstruction(
                model,
                data,
                evaluation_indices,
                tokenizer,
                use_amp,
                token_free,
            )
            metrics.update({f"val/{name}": value for name, value in reconstruction.items()})

        if device.type == "cuda":
            metrics["gpu/peak_memory_mb"] = torch.cuda.max_memory_allocated() / 1024**2
            torch.cuda.reset_peak_memory_stats()
        if run is not None:
            run.log(metrics, step=global_step)

        message = (
            f"epoch={epoch:02d} train_loss={train_loss:.4f} "
            f"train_acc={train_accuracy:.4f} val_loss={val_loss:.4f} "
            f"val_acc={val_accuracy:.4f}"
        )
        if "val/sequence_accuracy" in metrics:
            message += (
                f" bit_acc={metrics['val/bit_accuracy']:.4f}"
                f" sequence_acc={metrics['val/sequence_accuracy']:.4f}"
                f" levenshtein={metrics['val/levenshtein']:.4f}"
                f" bleu={metrics['val/bleu']:.4f}"
                f" rouge_l={metrics['val/rouge_l']:.4f}"
                f" bert_score={metrics['val/bert_score']:.4f}"
            )
        logging.info(message)

    if run is not None:
        run.finish()


if __name__ == "__main__":
    runs = {
        "c1-base": (TransformerBase, False),
        "c2-RoPE": (TransformerRoPE, False),
        "c3-GQA": (TransformerGQA, False),
        "c4-RMS": (TransformerRMS, False),
        "c5-BLT": (BLT, True),
    }

    for run_name, (model_class, token_free) in runs.items():
        main(run_name, model_class, token_free)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
