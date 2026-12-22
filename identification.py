"""Prediction-error objectives and the PEM-MHE, Joint-MHE, EKF, and SUBNET methods."""
import copy
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from data import DatasetPytorch, OBSERVED_STATE_INDICES, aligned_features
from estimation import (
    ObserverMHEAcados, calculate_MHE_constraint_batch, calculate_MHE_loss_batch,
    compute_mhe_estimations_multistart, ekf_warmstart_windows, tensor_parameters, terminal_excluded_ekf_warmstart,
)
from gradients import (
    adjoint_decomposition_batch, build_KKT_blocks_batch, solve_block_tridiagonal_batch,
)
from models import TRUE_PHYSICS_PARAMS, car_physics_raw_params, load_authors_model
from utils import ROOT, load_car_model_params, save_car_model_params, save_metrics


def calculate_PEM_loss(y_batch, xest_batch, C):
    C = torch.as_tensor(C, dtype=xest_batch.dtype, device=xest_batch.device)
    residual = xest_batch[:, -1]@C.T-y_batch[:, -1]
    return .5*residual.square().sum(dim=1).mean()


def evaluate_PEM_loss(loader, C):
    dataset = loader.dataset
    ys = torch.as_tensor(dataset.y, dtype=dataset.xhats.dtype)
    return calculate_PEM_loss(ys, dataset.xhats, C).item()


class PEMMHE:
    def __init__(self, model, config, data):
        self.model, self.config, self.data = model, config, data
        self.params = tensor_parameters(config)
        self.observer = ObserverMHEAcados(config)
        self.loaders = {split: DataLoader(DatasetPytorch(data, split),
                        batch_size=config.batch_size, shuffle=False) for split in data}

    def update_params(self):
        self.observer.update_params(self.model.sbar.detach().numpy(), self.model.Sigmainv.detach().numpy())

    def solve_windows(self, split, warmstart=None):
        dataset = self.loaders[split].dataset
        if warmstart is None and dataset.xhats is not None:
            warmstart = dataset.xhats.numpy()
        size = len(dataset) if self.observer.queue is not None else self.config.batch_size
        results = []
        for first in range(0, len(dataset), size):
            block = slice(first, first + size)
            seed = None if warmstart is None else warmstart[block]
            results.append(self.observer.estimate_batch(dataset.u[block], dataset.y[block], True, seed))
        estimates = (np.concatenate(values) for values in zip(*results))
        dataset.xhats, dataset.whats, dataset.mus = (
            torch.as_tensor(values, dtype=torch.float32) for values in estimates)

    def estimate(self, split, warmstart=None):
        self.update_params()
        self.solve_windows(split, warmstart)
        return evaluate_PEM_loss(self.loaders[split], self.config.C)

    def estimate_from_ekf(self, split, initial_hidden_states):
        """Initialize MHE from EKF/RTS histories that exclude the prediction target."""
        self.update_params()
        loader = self.loaders[split]
        history = {"u": loader.dataset.u, "y": loader.dataset.y}
        candidates = np.stack([terminal_excluded_ekf_warmstart(
            self.model, history, initial_hidden_state=value) for value in initial_hidden_states])
        compute_mhe_estimations_multistart(self.observer, loader, candidates, max_attempts=3)
        return evaluate_PEM_loss(loader, self.config.C)

    def backward(self):
        """Accumulate -d(F^T lambda)/d alpha with primal, dual, and adjoint fixed."""
        loader = self.loaders["train"]
        for us, ys, xs, ws, mus in loader:
            with torch.no_grad():
                blocks = build_KKT_blocks_batch(self.params, self.model, xs, ws, us, ys)
                adjoint = solve_block_tridiagonal_batch(*blocks)
            lambda_x, lambda_w, lambda_H = adjoint_decomposition_batch(self.params, adjoint)
            xs = xs.detach().requires_grad_(True)
            ws = ws.detach().requires_grad_(True)
            M = calculate_MHE_loss_batch(self.params, self.model, xs, ws, us, ys)
            H = calculate_MHE_constraint_batch(self.params, self.model, xs, ws, us, ys)
            H = H.reshape(-1, self.config.horizon, self.config.nx)
            lagrangian = M.sum() + torch.sum(mus * H)
            grad_x, grad_w = torch.autograd.grad(lagrangian, (xs, ws), create_graph=True)
            surrogate = -(torch.sum(grad_x*lambda_x) + torch.sum(grad_w*lambda_w)
                          + torch.sum(H*lambda_H)) / len(loader.dataset)
            surrogate.backward()


def train_pem_mhe(problem, optimizer, scheduler, warmstarts, output_dir, *, simulation,
                  target, patience, validation_interval, refresh,
                  iteration_limit=None):
    """Select by training PEM in simulation and validation PEM on vehicle data."""
    import csv
    from time import perf_counter
    from torch.utils.tensorboard import SummaryWriter

    model, observer = problem.model, problem.observer
    checkpoint = output_dir / "model_params_opt.pth"
    output_dir.mkdir(parents=True)
    splits = ("train", "val")
    step = 0
    total_mhe = 0.0

    def solve(split, phase, seed=None):
        nonlocal total_mhe
        loader = problem.loaders[split]
        start = perf_counter()
        if simulation and step == 0:
            compute_mhe_estimations_multistart(observer, loader, seed)
        else:
            problem.solve_windows(split, seed)
        seconds = perf_counter() - start
        total_mhe += seconds
        timings.writerow((step, phase, split, seconds))
        loss = evaluate_PEM_loss(loader, problem.config.C)
        if not np.isfinite(loss):
            raise FloatingPointError(f"Non-finite {split} PEM at iteration {step}")
        return loss

    def save_best():
        save_car_model_params(model, checkpoint)
        return step, train, val

    with (SummaryWriter(output_dir) as writer,
          (output_dir / "mhe_timing.csv").open("w", newline="") as mhe_file,
          (output_dir / "iteration_timing.csv").open("w", newline="") as iteration_file):
        timings = csv.writer(mhe_file, lineterminator="\n")
        iterations = csv.writer(iteration_file, lineterminator="\n")
        timings.writerow(("iteration", "phase", "split", "mhe_seconds"))
        iterations.writerow(("iteration", "mhe_seconds", "total_seconds"))
        started = perf_counter()
        if simulation:
            # The reference solves are timed but never used to select or update the model.
            observer.update_params(observer.sbar, observer.Sigmainv, theta=TRUE_PHYSICS_PARAMS)
            for split in splits:
                solve(split, "ground_truth_reference", warmstarts[split])
            problem.update_params()
        train, val = (solve(s, "initialization", warmstarts[s]) for s in splits)
        measured_time = total_mhe
        selected = save_best()
        best = reference = train if simulation else val
        stale = 0
        writer.add_scalar("PEM/train", train, 0)
        writer.add_scalar("PEM/val", val, 0)
        reason = "train_target" if simulation and train <= target else None

        while reason is None:
            start = perf_counter()
            previous_mhe = total_mhe
            step += 1
            optimizer.zero_grad(set_to_none=True)
            problem.backward()
            for group in optimizer.param_groups:
                if group["name"] not in ("physics", "NN"):
                    continue
                norm = sum(p.grad.square().sum() for p in group["params"] if p.grad is not None)
                if not 0 < norm < float("inf"):
                    raise FloatingPointError(f"Invalid {group['name']} gradient at iteration {step}")
            optimizer.step()
            problem.update_params()
            train = solve("train", "after_update")
            reached = simulation and train <= target
            validate = step % validation_interval == 0 or reached
            if validate:
                val = solve("val", "after_update")

            if simulation or validate:
                physics = optimizer.param_groups[0]
                old_lr = physics["lr"]
                scheduler.step(train if simulation else val)
                if refresh and physics["lr"] < old_lr:
                    seeds = {s: ekf_warmstart_windows(model, problem.data[s]) for s in splits}
                    train, val = (solve(s, "warmstart_refresh", seeds[s]) for s in splits)

                # Every strict improvement selects a checkpoint. Only significant
                # improvements reset patience, and IAC counts checks at minimum LR.
                score = train if simulation else val
                if score < best:
                    best = score
                    selected = save_best()
                at_min = physics["lr"] <= scheduler.min_lrs[0] * (1 + 1e-9)
                if (not simulation and not at_min) or score < reference * (1 - scheduler.threshold):
                    reference, stale = score, 0
                else:
                    stale += 1
                if score <= target:
                    reason = "train_target" if simulation else "target_val_pem_reached"
                elif stale >= patience:
                    reason = "train_plateau_before_target" if simulation else "plateau_at_min_lr"

            if reason is None and step == iteration_limit:
                reason = "iteration_limit"
            writer.add_scalar("PEM/train", train, step)
            if validate:
                writer.add_scalar("PEM/val", val, step)
            duration = perf_counter() - start
            measured_time += duration
            iterations.writerow((step, total_mhe - previous_mhe, duration))
            if validate:
                mhe_file.flush()
                iteration_file.flush()

        best_step, train, val = selected
        if simulation:
            if reason != "train_target":
                load_car_model_params(model, checkpoint)
                problem.update_params()
                train, val = (solve(s, "final_selection") for s in splits)
            np.savez_compressed(output_dir / "selected_mhe_estimates.npz",
                                **{s + "_xhats": problem.loaders[s].dataset.xhats.numpy() for s in splits})
        # Ex3 counts initial MHE solves and completed iterations for both serial and parallel runs.
        elapsed = perf_counter() - started if simulation else measured_time
    save_metrics(output_dir, train, val, best_step, elapsed_seconds=elapsed,
                 mhe_seconds=total_mhe, mhe_threads=problem.config.num_threads,
                 logged_iterations=step, stop_reason=reason)


def joint_mhe_components(model, states, us, ys, sbar, Sigmainv, Qinv, Rinv, C, sample_time=0.02):
    """Reduced MHE objective after eliminating w and eta for E=I and F=I."""
    batch_size, horizon, nx = us.shape[0], us.shape[1], states.shape[2]
    predicted = model.discrete(states[:, :-1].reshape(batch_size * horizon, nx),
                               us.reshape(batch_size * horizon, -1)).reshape(batch_size, horizon, nx)
    process_residual = (states[:, 1:] - predicted) / sample_time
    measurement_residual = states[:, 1:-1] @ C.T - ys[:, :-1]
    arrival_residual = states[:, 0] - sbar
    arrival = torch.sum(Sigmainv * arrival_residual.square(), dim=1)
    process = torch.einsum("bki,ij,bkj->b", process_residual, Qinv, process_residual)
    measurement = torch.einsum("bki,ij,bkj->b", measurement_residual, Rinv, measurement_residual)
    return {"total": torch.mean(arrival + process + measurement), "arrival": torch.mean(arrival),
            "process": torch.mean(process), "measurement": torch.mean(measurement)}


def one_step_pem(model, states, us, ys, observed_indices=OBSERVED_STATE_INDICES):
    """Predict y[N] from xhat[N-1] and u[N-1], without using y[N] in estimation."""
    prediction = model.discrete(states[:, -2], us[:, -1])
    residual = prediction[:, observed_indices] - ys[:, -1]
    return 0.5 * torch.mean(torch.sum(residual.square(), dim=1)), prediction


def ekf_pem_loss(model, tensors, C):
    x, u, y = tensors
    residual = model.discrete(x, u) @ C.T - y
    return 0.5 * residual.square().sum(dim=1).mean()


def train_ekf_pem(model, tensors, C, output_dir, writer, iterations=100, patience=15):
    model.double().set_train_flag('physics')
    optimizer = torch.optim.LBFGS(
        car_physics_raw_params(model),
        lr=0.5,
        max_iter=20,
        max_eval=25,
        history_size=50,
        tolerance_grad=1e-10,
        tolerance_change=1e-12,
        line_search_fn='strong_wolfe'
    )
    best, stale = (float('inf'), 0)
    history = []
    for step in range(iterations + 1):
        if step:

            def closure():
                optimizer.zero_grad(set_to_none=True)
                loss = ekf_pem_loss(model, tensors['train'], C)
                loss.backward()
                return loss
            optimizer.step(closure)
        with torch.no_grad():
            train_pem = float(ekf_pem_loss(model, tensors['train'], C))
            val_pem = float(ekf_pem_loss(model, tensors['val'], C))
        history.append((step, train_pem, val_pem))
        if val_pem < best - 1e-12:
            best, stale = (val_pem, 0)
            best_state = copy.deepcopy(model.state_dict())
            metrics = {'train_pem': train_pem, 'val_pem': val_pem, 'selected_step': step}
            save_car_model_params(model, output_dir / 'model_params_opt.pth')
        else:
            stale += int(step > 0)
        writer.add_scalar('PEM/train', train_pem, step)
        writer.add_scalar('PEM/val', val_pem, step)
        if stale >= patience:
            break
    model.load_state_dict(best_state)
    return (metrics, np.asarray(history))


class SUBNET:

    def __init__(self, data, nx, width, depth, batch_size, weight_decay, seed):
        sys.path.insert(0, str(ROOT / 'repos' / 'deepSI'))
        import deepSI

        self.batch_size, self.weight_decay, self.seed = (batch_size, weight_decay, seed)
        train = data['train']
        self.nx = nx
        self.horizon, self.nu, self.ny = (train['u'].shape[1], train['u'].shape[2], train['y'].shape[2])
        self.normalization = {}
        for name in ('u', 'y'):
            self.normalization[name + '_mean'] = train[name].mean(axis=(0, 1))
            self.normalization[name + '_std'] = train[name].std(axis=(0, 1))
        for name in ('u_std', 'y_std'):
            self.normalization[name] = np.maximum(self.normalization[name], 1e-08)
        self.data = data
        self.prepare_tensors()
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.model = deepSI.fit_systems.SS_encoder(
            nx=nx,
            na=self.horizon - 1,
            nb=self.horizon - 1,
            feedthrough=False
        )
        for prefix in ('e', 'f', 'h'):
            setattr(self.model, prefix + '_n_nodes_per_layer', width)
            setattr(self.model, prefix + '_n_hidden_layers', depth)
        self.model.init_model(
            nu=self.nu,
            ny=self.ny,
            device='cpu',
            auto_fit_norm=False,
            optimizer_kwargs={'lr': 0.0003, 'weight_decay': weight_decay}
        )
        self.parameters = [p for group in self.model.parameters for p in group['params']]

    def prepare_tensors(self):
        norm = self.normalization
        self.datasets = {}
        for split, values in self.data.items():
            u = (values['u'] - norm['u_mean']) / norm['u_std']
            y = (values['y'] - norm['y_mean']) / norm['y_std']
            arrays = (u[:, :-1], y[:, :-1], u[:, -1], y[:, -1], values['y'][:, -1])
            self.datasets[split] = TensorDataset(*(torch.as_tensor(a, dtype=torch.float32) for a in arrays))
        self.y_mean = torch.as_tensor(norm['y_mean'], dtype=torch.float32)
        self.y_std = torch.as_tensor(norm['y_std'], dtype=torch.float32)

    def predict(self, u_history, y_history, u_terminal):
        history = torch.cat((u_history.flatten(1), y_history.flatten(1)), dim=1)
        z = self.model.encoder(history)
        z = self.model.fn(torch.cat((z, u_terminal), dim=1))
        return self.model.hn(z)

    def evaluate(self, split):
        self.model.eval()
        raw_error, normalized_error, count = (0.0, 0.0, 0)
        per_output = 'test' in self.datasets  # IAC sums squared errors per output.
        if per_output:
            raw_error = torch.zeros(self.ny, dtype=torch.float64)
        with torch.no_grad():
            for batch in DataLoader(self.datasets[split], batch_size=self.batch_size):
                u, y, terminal_u, target_norm, target = batch
                prediction_norm = self.predict(u, y, terminal_u)
                squared = (prediction_norm * self.y_std + self.y_mean - target).square()
                raw_error += squared.sum(dim=0) if per_output else squared.sum().item()
                normalized_error += ((prediction_norm - target_norm) ** 2).sum().item()
                count += len(target)
        if per_output:
            raw_error = raw_error.sum().item()
        return raw_error / (2 * count), normalized_error / (self.ny * count)

    def state(self):
        return {key: copy.deepcopy(getattr(self.model, key).state_dict()) for key in ('encoder', 'fn', 'hn')}

    def load(self, checkpoint):
        for name in ('encoder', 'fn', 'hn'):
            getattr(self.model, name).load_state_dict(checkpoint[name])
        for name in self.normalization:
            self.normalization[name] = np.asarray(checkpoint[name])
        self.prepare_tensors()

    def train(self, stages, writer, output_dir):
        import csv

        best_val = float('inf')
        step = 0
        with (output_dir / 'history.csv').open('w', newline='') as stream:
            log = csv.writer(stream, lineterminator='\n')
            log.writerow(('phase', 'epoch', 'train_pem', 'val_pem', 'train_normalized_mse',
                          'val_normalized_mse', 'learning_rate'))
            for phase, lr, epochs in stages:
                normalized = phase == 'normalized'
                optimizer = torch.optim.Adam(self.parameters, lr=lr, weight_decay=self.weight_decay)
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, factor=0.3, patience=200, cooldown=20, min_lr=1e-6)
                loader = DataLoader(self.datasets['train'], batch_size=self.batch_size, shuffle=True,
                                    generator=torch.Generator().manual_seed(self.seed))
                best_train = float('inf')
                for epoch in range(epochs + 1):
                    if epoch:
                        self.train_epoch(loader, optimizer, normalized)
                    train_pem, train_norm = self.evaluate('train')
                    val_pem, val_norm = self.evaluate('val')
                    if epoch:
                        scheduler.step(train_norm if normalized else train_pem)

                    # Start raw PEM training from the lowest training PEM in stage 1.
                    if normalized and train_pem < best_train:
                        best_train, start_raw = train_pem, self.state()
                    # Select a single validation checkpoint across both stages.
                    if val_pem < best_val:
                        best_val = val_pem
                        stats = {k: torch.as_tensor(v) for k, v in self.normalization.items()}
                        torch.save(dict(**self.state(), **stats, phase=phase, epoch=epoch,
                                        train_pem=train_pem, val_pem=val_pem, nx=self.nx),
                                   output_dir / 'model_params_opt.pth')
                    log.writerow((phase, epoch, train_pem, val_pem, train_norm, val_norm,
                                  optimizer.param_groups[0]['lr']))
                    writer.add_scalar('PEM/train', train_pem, step)
                    writer.add_scalar('PEM/val', val_pem, step)
                    step += 1
                if normalized:
                    for name, values in start_raw.items():
                        getattr(self.model, name).load_state_dict(values)

    def train_epoch(self, loader, optimizer, normalized):
        self.model.train()
        for u, y, terminal_u, target_norm, target in loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = self.predict(u, y, terminal_u)
            if normalized:
                loss = torch.nn.functional.mse_loss(prediction, target_norm)
            else:
                residual = prediction * self.y_std + self.y_mean - target
                loss = 0.5 * residual.square().sum(dim=1).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite SUBNET loss")
            loss.backward()
            optimizer.step()


class AdaptivePEM:

    def __init__(self, data, histories, config, C, iac=False, batch_size=32, seed=0, scaler=None):
        from sklearn.preprocessing import StandardScaler
        self.config, self.batch_size, self.seed = (config, batch_size, seed)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.C = torch.as_tensor(C, dtype=torch.float32, device=self.device)
        self.model = load_authors_model(iac)(config).to(self.device)
        features = {s: aligned_features(d, histories[s]) for s, d in data.items()}
        self.scaler = scaler or StandardScaler().fit(features['train'][0].reshape(-1, 7))
        self.datasets = {}
        for split, (network, physics, target) in features.items():
            normalized = self.scaler.transform(network.reshape(-1, 7)).reshape(network.shape)
            self.datasets[split] = TensorDataset(*(torch.as_tensor(v, dtype=torch.float32) for v in (
                physics,
                normalized,
                target
            )))

    def predict(self, physics, history):
        hidden = self.model.init_hidden(len(physics)) if self.model.is_rnn else None
        prediction, _, parameters = self.model(physics, history, hidden)
        return (prediction, parameters)

    def evaluate(self, split):
        self.model.eval()
        squared_error = torch.zeros(len(self.C), device=self.device)
        parameter_sum = torch.zeros(len(self.model.sys_params), device=self.device)
        count = 0
        with torch.no_grad():
            for physics, history, target in DataLoader(self.datasets[split], batch_size=self.batch_size):
                prediction, parameters = self.predict(physics.to(self.device), history.to(self.device))
                squared_error += ((prediction @ self.C.T - target.to(self.device)) ** 2).sum(dim=0)
                parameter_sum += parameters.sum(dim=0)
                count += len(target)
        return {
            'pem': 0.5 * (squared_error / count).sum().item(),
            'parameter_mean': (parameter_sum / count).cpu().numpy()
        }

    def train_epoch(self):
        self.model.train()
        loader = DataLoader(
            self.datasets['train'],
            batch_size=self.batch_size,
            shuffle=True,
            generator=self.generator
        )
        for physics, history, target in loader:
            self.model.optimizer.zero_grad(set_to_none=True)
            prediction, _ = self.predict(physics.to(self.device), history.to(self.device))
            loss = 0.5 * ((prediction @ self.C.T - target.to(self.device)) ** 2).sum(dim=1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
            self.model.optimizer.step()

    def save(self, path, step, metrics, ekf_params):
        torch.save(
            {'state_dict': self.model.state_dict(), 'config': self.config, 'epoch': step, 'train_metrics': metrics['train'], 'val_metrics': metrics['val'], 'scaler_mean': self.scaler.mean_, 'scaler_scale': self.scaler.scale_, 'ekf_physics_params': ekf_params},
            path
        )
