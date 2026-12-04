import copy
import os

import numpy as np
import torch
import tqdm

from metrics.metrics import compute_metrics, display_metrics
from models.BaseTorchModel import load_torch_checkpoint, save_torch_training_checkpoint
from utils.enums import Tasks

_NON_SERIALIZABLE = {'train_loss_fn', 'raw_load_fn', 'optimizer', 'preproc_config',
                     'explain_enabled', 'explanation_methods', 'class_weights'}


def _compute_loss(config, y_hat, y):
    """Compute loss, using class weights for balanced training if configured."""
    cw = config.get('class_weights')
    if cw is not None:
        cw = cw.to(y_hat.device)
        ce_in = y_hat.transpose(1, 2) if y_hat.ndim >= 3 else y_hat
        ls = config.get('label_smoothing', 0.0)
        return torch.nn.CrossEntropyLoss(weight=cw, label_smoothing=ls)(ce_in.float(), y.squeeze(-1).long())
    return config['train_loss_fn'](y_hat, y)


def _print_confusion_matrix(y_true, y_pred, n_classes):
    """Print confusion matrix with per-class precision and recall."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    w = 10
    header = ' ' * w + ''.join(f'{"Pred " + str(c):>{w}}' for c in range(n_classes)) + f'{"Recall":>{w}}'
    print(f"\nConfusion Matrix:")
    print(header)
    for i in range(n_classes):
        row_total = cm[i].sum()
        recall = cm[i, i] / row_total if row_total > 0 else 0
        line = f'{"True " + str(i):>{w}}'
        for j in range(n_classes):
            line += f'{cm[i, j]:>{w}}'
        line += f'{recall:>{w}.1%}'
        print(line)
    line = f'{"Precision":>{w}}'
    for j in range(n_classes):
        col_total = cm[:, j].sum()
        prec = cm[j, j] / col_total if col_total > 0 else 0
        line += f'{prec:>{w}.1%}'
    print(line)


def save_model_object(model, config):
    if config.get('model_type') == 'torch':
        ext = 'pyt'
    else:
        ext = 'skl'
    model_save_path = config['logging_folder'] / f"BestTrialModel_{config['experiment_name']}.{ext}"

    copy_of_model = copy.deepcopy(model)
    if isinstance(model, torch.nn.Module):
        copy_of_model = copy_of_model.to('cpu')

    copy_of_model.config = {k: v for k, v in copy_of_model.config.items() if k not in _NON_SERIALIZABLE}

    with open(model_save_path, 'wb') as f:
        torch.save(copy_of_model, f)
        print(f"Saved model to {model_save_path}")
    return model_save_path


def load_model_object(path, config):
    device = config['device']
    loaded_model = torch.load(path, weights_only=False, map_location=torch.device(device))

    loaded_model.config['device'] = device
    loaded_model.config['num_threads'] = config.get('num_threads', 1)

    if hasattr(loaded_model, 'model') and hasattr(loaded_model.model, 'n_jobs'):
        loaded_model.model.n_jobs = config.get('num_threads', 1)

    return loaded_model


def sk_fit_model(config, model, data_dict):
    orig_train_x, orig_train_y = data_dict['train']['x'], data_dict['train']['y']
    orig_val_x, orig_val_y = data_dict['val']['x'], data_dict['val']['y']
    orig_test_x, orig_test_y = data_dict['test']['x'], data_dict['test']['y']

    if config.get('use_sliding_window', False):
        train_x, train_y = orig_train_x, orig_train_y
        val_x, val_y = orig_val_x, orig_val_y
        test_x, test_y = orig_test_x, orig_test_y
    else:
        train_x, train_y = model.format_input_data(x=orig_train_x, y=orig_train_y)
        val_x, val_y = model.format_input_data(x=orig_val_x, y=orig_val_y)
        test_x, test_y = model.format_input_data(x=orig_test_x, y=orig_test_y)

    if len(train_y.shape) == 1:
        train_y = np.expand_dims(train_y, axis=1)
    if len(val_y.shape) == 1:
        val_y = np.expand_dims(val_y, axis=1)
    if len(test_y.shape) == 1:
        test_y = np.expand_dims(test_y, axis=1)

    model.validation_result = np.inf
    import inspect
    if 'eval_set' in inspect.signature(model.fit).parameters:
        model.fit(train_x, train_y, eval_set=[val_x, val_y])
    else:
        model.fit(train_x, train_y)

    # Compute val forward pass once, derive all val outputs from it
    val_logits = model.forward(val_x)
    if Tasks.REQUIRES_LABEL(config['task']):
        val_probs = val_logits
        val_preds = val_logits.argmax(axis=-1)
        if hasattr(model, 'isMultiLabel') and not model.use_sliding_window:
            if model.isMultiLabel and isinstance(val_probs, list):
                val_probs = np.stack(val_probs, axis=1)
    else:
        val_probs, val_preds = [], []

    if config.get('test_only', None) is None:
        validation_score = _compute_loss(config,
            torch.from_numpy(val_logits.squeeze()),
            torch.from_numpy(orig_val_y.squeeze())
        ).item()
        print(f"Validation Score: {validation_score}")
    else:
        validation_score = 0

    model.validation_result = validation_score

    best_model_metric = config.get('best_model_metric', 'loss')
    if best_model_metric != 'loss':
        val_metrics = compute_metrics('val', config, logits=val_logits, y_prob=val_probs, y_pred=val_preds, y_true=val_y)
        if best_model_metric in val_metrics:
            model.validation_result = val_metrics[best_model_metric]

    # Compute test forward pass once, derive all test outputs from it
    test_logits = model.forward(test_x)
    if Tasks.REQUIRES_LABEL(config['task']):
        test_probs = test_logits
        test_preds = test_logits.argmax(axis=-1)
        if hasattr(model, 'isMultiLabel') and hasattr(model, 'use_sliding_window') and not model.use_sliding_window:
            if model.isMultiLabel and isinstance(test_probs, list):
                test_probs = np.stack(test_probs, axis=1)
    else:
        test_probs = []
        test_preds = []

    test_score = _compute_loss(config,
        torch.from_numpy(test_logits.squeeze()),
        torch.from_numpy(orig_test_y.squeeze())
    ).item()
    print(f"Test Score: {test_score}")

    test_metrics = compute_metrics('test', config, logits=test_logits, y_prob=test_probs, y_pred=test_preds, y_true=test_y)
    display_metrics(test_metrics)

    if Tasks.REQUIRES_LABEL(config['task']):
        _print_confusion_matrix(test_y.flatten().astype(int), test_preds.flatten().astype(int), config['output_shape'][-1])

    test_metrics['Dataset'] = config['ds_display_name']
    test_metrics['Epoch'] = 'Testing'
    test_metrics['Model'] = config['model_name']

    return test_metrics


def train_model(config, model, dataloaders):
    n_epochs = config['n_epochs']
    config['avg_train_losses'] = {}
    config['val_crit'] = {}

    train_dl = dataloaders['train']
    val_dl = dataloaders['val']

    # GPU optimizations (set once before training)
    if 'cuda' in str(config.get('device', '')):
        torch.backends.cudnn.benchmark = config.get('cudnn_benchmark', True)
        if config.get('allow_tf32', True):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    if config.get('torch_compile', False):
        try:
            print("INFO - Compiling model with torch.compile()")
            model = torch.compile(model)
        except Exception as e:
            print(f"WARNING - torch.compile() failed ({e}), continuing without compilation.")

    # Pre-compute fixed features (e.g., MiniRocket backbone) if supported
    if hasattr(model, 'precompute_features'):
        model.precompute_features(dataloaders)

    # LR scheduler (cosine annealing by default)
    lr_scheduler = None
    if config.get('lr_scheduler', 'cosine') == 'cosine':
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            model.optimizer, T_max=n_epochs, eta_min=config.get('lr_min', 1e-6)
        )
        print(f"INFO - Using CosineAnnealingLR (lr={config['lr']} -> {config.get('lr_min', 1e-6)} over {n_epochs} epochs)")

    best_model_metric = config.get('best_model_metric', 'loss')
    metric_mode = config.get('best_model_metric_mode', 'min')
    best_res = np.inf if metric_mode == 'min' else -np.inf
    model.validation_result = best_res
    model.best_epoch = 0
    nochange_epochs = 0

    for ep in range(1, n_epochs):
        train_epoch(ep, model, train_dl, config)
        if lr_scheduler is not None:
            lr_scheduler.step()

        if ep % config.get('calc_metrics_every_k', 5) == 0:
            epoch_val_metrics = test_epoch("val", ep, model, val_dl, config)

            val_criterion = epoch_val_metrics.get(best_model_metric)
            if val_criterion is not None:
                improved = (val_criterion < best_res) if metric_mode == 'min' else (val_criterion > best_res)
                if improved:
                    best_res = val_criterion
                    model.validation_result = val_criterion
                    model.best_epoch = ep
                    nochange_epochs = 0

                    str_metric = f"{val_criterion:.4f}"
                    save_path = config['trial_folder'] / f"{config['experiment_name']}_ep{ep}_{best_model_metric}{str_metric}.pyt"
                    if config.get('best_model_loc') and os.path.isfile(config['best_model_loc']):
                        os.remove(config['best_model_loc'])
                    config['best_model_loc'] = save_path
                    save_torch_training_checkpoint(model, save_path)
                else:
                    nochange_epochs += 1

                if config.get('earlystop_valchecks_patience') is not None:
                    if nochange_epochs >= config['earlystop_valchecks_patience']:
                        print(f"INFO - EARLY STOPPING! No improvement in {best_model_metric} for {nochange_epochs} validation checks. Best was {best_res}")
                        break

        if ep % config.get('display_metrics_every_k', 1) == 0:
            display_metrics(epoch_val_metrics)

    print(f"Best Validation {best_model_metric}: {model.validation_result}")

    test_dl = dataloaders['test']
    has_checkpoint = config.get('best_model_loc') is not None and os.path.isfile(config['best_model_loc'])
    final_test_metrics = test_epoch("test", 0, model, test_dl, config, load_best=has_checkpoint)
    display_metrics(final_test_metrics)
    return final_test_metrics


def train_epoch(epoch_num, model, dataloader, config):
    model.train()
    epoch_losses = []

    use_autocast = config.get('use_autocast', False)

    with tqdm.tqdm(dataloader, unit="batch", desc="Running...", postfix="", leave=config.get('tqdm_keep_bar', False)) as tepoch:
        for batch_num, batch_data in enumerate(tepoch):
            model.pre_iter(batch_data=batch_data)
            with torch.cuda.amp.autocast(enabled=use_autocast):
                model_outs = model(batch_data)
                loss = _compute_loss(config, model_outs, batch_data['y'])

            if use_autocast:
                model.scaler.scale(loss).backward()
                model.scaler.unscale_(model.optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                model.scaler.step(model.optimizer)
                model.scaler.update()
                model.optimizer.zero_grad(set_to_none=True)
            else:
                model.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                model.optimizer.step()

            epoch_losses.append(loss.detach().item())
            model.post_iter(batch_data=batch_data)
            tepoch.set_description(f"Training Epoch {epoch_num} ... Loss: {np.mean(epoch_losses):.4f}")

    model.post_epoch(epoch_loss_vals=epoch_losses, epoch_num=epoch_num, exp_name=config['experiment_name'])


def test_epoch(epoch_type, epoch_num, model, dataloader, config, load_best=False):
    if epoch_type != 'val':
        epoch_num = 'Testing'

    if load_best:
        load_torch_checkpoint(model, config, model.optimizer)
    model.eval()

    with torch.no_grad():
        test_losses = []
        epoch_logits = []
        epoch_labels = []

        for batch_data in tqdm.tqdm(dataloader, unit="batch", leave=config.get('tqdm_keep_bar', False)):
            logits = model(batch_data)

            loss = _compute_loss(config, logits, batch_data['y'])

            epoch_logits.append(logits.detach().cpu())
            epoch_labels.append(batch_data['y'].detach().cpu())
            test_losses.append(loss.detach().item())

        epoch_metrics = {
            'Dataset': config['ds_display_name'],
            'Model': config['model_name'],
            'Epoch': epoch_num,
            'loss': np.mean(test_losses),
        }
        epoch_metrics.update(compute_metrics(epoch_type, config, logits=epoch_logits, y_true=epoch_labels))

        if epoch_type != 'val' and Tasks.REQUIRES_LABEL(config['task']):
            all_logits = torch.cat(epoch_logits, dim=0)
            all_labels = torch.cat(epoch_labels, dim=0)
            preds = all_logits.argmax(dim=-1).flatten().numpy()
            true = all_labels.squeeze(-1).flatten().long().numpy()
            _print_confusion_matrix(true, preds, config['output_shape'][-1])

        return epoch_metrics
