import torch
import torch.nn as nn
from tqdm import tqdm
import yaml
import argparse
import time
from torch_geometric.loader import DataLoader
from torch_geometric.nn.pool import global_mean_pool
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel
import torch.distributed as dist
from torchmetrics.aggregation import CatMetric
from easydict import EasyDict
import wandb
import uuid
import os
import shutil
import pickle
import sys
sys.path.append('./')

from experiments.fixddp import DistributedSamplerNoDuplicate
from datasets.nbody import NBody
from models.EGTN import EGTN
from diffusion.GeoTFM import GeoTFM
from utils.misc import set_seed, gather_across_gpus

torch.multiprocessing.set_sharing_strategy('file_system')


def save_checkpoint(path, model, optimizer, epoch, tot_step, best_val_metric, best_val_mse):
    state = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
    tmp_path = path + '.tmp'
    torch.save({
        'model': state,
        'optimizer': optimizer.state_dict(),
        'epoch': epoch,
        'tot_step': tot_step,
        'best_val_metric': best_val_metric,
        'best_val_mse': best_val_mse,
    }, tmp_path)
    os.replace(tmp_path, path)


def build_model_kwargs(data, mode, cond_mask_intervals=None, tot_len=None):
    model_kwargs = {
        'h': data.h,
        'edge_index': data.edge_index,
        'edge_attr': data.edge_attr,
        'batch': data.batch,
    }
    x_start = data.x
    if mode == 'cond':
        cond_mask = torch.zeros(1, 1, x_start.size(-1)).to(x_start)
        for interval in cond_mask_intervals:
            cond_mask[..., interval[0]: interval[1]] = 1
        model_kwargs['cond_mask'] = cond_mask
        model_kwargs['x_given'] = x_start
        x_target = x_start[..., ~cond_mask.view(-1).bool()]
    else:
        model_kwargs['x_given'] = x_start
        x_target = x_start[..., :tot_len]
    return model_kwargs, x_target


def run(rank, world_size, args):

    # Load args
    yaml_file = args.train_yaml_file
    with open(yaml_file, 'r') as f:
        params = yaml.safe_load(f)
    config = EasyDict(params)

    # Save args yaml file
    output_path = os.path.join(config.train.output_base_path, config.train.exp_name)
    if rank == 0:
        if not os.path.exists(output_path):
            os.makedirs(output_path)
        shutil.copy(yaml_file, output_path)

    set_seed(config.train.seed)

    # Load dataset
    dataset_train = NBody(**config.data.train)
    dataset_val = NBody(**config.data.val)

    if world_size > 1:
        sampler_train = DistributedSampler(dataset_train)
        sampler_val = DistributedSamplerNoDuplicate(dataset_val, shuffle=False, drop_last=False)
    else:
        sampler_train = None
        sampler_val = None

    dataloader_train = DataLoader(dataset_train, batch_size=config.train.batch_size // world_size,
                                  shuffle=(sampler_train is None), sampler=sampler_train, pin_memory=True)
    dataloader_val = DataLoader(dataset_val, batch_size=config.train.eval_batch_size // world_size,
                                shuffle=False, sampler=sampler_val, pin_memory=True)

    # Init model and optimizer
    velocity_network = EGTN(**config.denoise_model).to(rank)
    if world_size > 1:
        velocity_network = DistributedDataParallel(velocity_network, device_ids=[rank])
    flow = GeoTFM(velocity_network=velocity_network, device=rank, **config.flow_matching)

    optimizer = torch.optim.Adam(velocity_network.parameters(), lr=config.train.lr)

    if rank == 0:
        id_file = os.path.join(output_path, 'wandb_id.txt')
        if os.path.exists(id_file):
            with open(id_file) as f:
                run_id = f.read().strip()
        else:
            run_id = uuid.uuid4().hex[:8]
            with open(id_file, 'w') as f:
                f.write(run_id)

        mode = 'disabled' if config.wandb.no_wandb else 'online'
        kwargs = {'entity': config.wandb.wandb_usr, 'name': config.train.exp_name,
                  'project': config.wandb.project, 'config': params,
                  'settings': wandb.Settings(_disable_stats=True), 'mode': mode,
                  'id': run_id, 'resume': 'allow'}
        wandb.init(**kwargs)
        wandb.save('*.txt')

    # Start training
    num_epochs = config.train.num_epochs
    tot_step = 0

    best_val_metric, best_val_mse = 1e10, 1e10
    reduce_placeholder = CatMetric()

    resume_path = args.resume
    if resume_path is None:
        candidate = os.path.join(output_path, 'ckpt_last.pt')
        if os.path.exists(candidate):
            resume_path = candidate

    start_epoch = 1
    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location=f'cuda:{rank}')
        target = velocity_network.module if hasattr(velocity_network, 'module') else velocity_network
        target.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt['epoch'] + 1
        tot_step = ckpt['tot_step']
        best_val_metric = ckpt['best_val_metric']
        best_val_mse = ckpt['best_val_mse']
        if rank == 0:
            print(f'Resumed from {resume_path} at epoch {start_epoch}')

    if rank == 0:
        progress_bar = tqdm(total=num_epochs, initial=start_epoch - 1)

    cond_mask_cfg = config.train.get('cond_mask', None)
    tot_len_cfg = config.train.get('tot_len', None)

    for epoch in range(start_epoch, num_epochs + 1):
        if rank == 0:
            progress_bar.set_description(f"Epoch {epoch}")
        velocity_network.train()
        if sampler_train is not None:
            sampler_train.set_epoch(epoch)

        train_loss_epoch, counter = torch.zeros(1).to(rank), torch.zeros(1).to(rank)

        for step, data in enumerate(dataloader_train):
            tot_step += 1

            data = data.to(rank)
            model_kwargs, x_target = build_model_kwargs(data, flow.mode, cond_mask_cfg, tot_len_cfg)

            training_losses = flow.training_losses(x_start=x_target, tau=None, model_kwargs=model_kwargs)
            loss = training_losses['loss']  # [BN]
            loss = global_mean_pool(loss, data.batch)  # [B]

            loss_mean = loss.mean()
            if not torch.isfinite(loss_mean):
                optimizer.zero_grad()
                if rank == 0:
                    print(f'[Warning] Non-finite loss at epoch {epoch}, step {tot_step}; skipping step.')
                continue

            loss_mean.backward()
            grad_norm = nn.utils.clip_grad_norm_(velocity_network.parameters(), 1.0)
            if not torch.isfinite(grad_norm):
                optimizer.zero_grad()
                if rank == 0:
                    print(f'[Warning] Non-finite grad_norm at epoch {epoch}, step {tot_step}; skipping step.')
                continue

            optimizer.step()
            optimizer.zero_grad()

            if world_size > 1:
                step_loss_synced = gather_across_gpus(loss.detach(), reduce_placeholder).mean().item()
            else:
                step_loss_synced = loss.detach().mean().item()
            if rank == 0 and tot_step % config.train.log_every_step == 0:
                wandb.log({"Step train loss": step_loss_synced}, commit=True, step=tot_step)
                logs = {"loss": step_loss_synced, "step": tot_step}
                progress_bar.set_postfix(**logs)

            train_loss_epoch = train_loss_epoch + loss.detach().sum()
            counter = counter + loss.size(0)

        if world_size > 1:
            train_loss_epoch = gather_across_gpus(train_loss_epoch, reduce_placeholder).sum().item()
            counter = gather_across_gpus(counter, reduce_placeholder).sum().item()
        else:
            train_loss_epoch = train_loss_epoch.sum().item()
            counter = counter.sum().item()

        if rank == 0 and counter > 0:
            wandb.log({"Epoch train loss": train_loss_epoch / counter}, commit=True)

        # Eval on validation set
        if epoch % config.train.eval_every_epoch == 0 and epoch != 0:
            if rank == 0:
                print(f'Validating at epoch {epoch}')
            velocity_network.eval()
            val_mse_epoch = torch.zeros(1).to(rank)
            val_ade_epoch = torch.zeros(1).to(rank)
            val_fde_epoch = torch.zeros(1).to(rank)
            counter = torch.zeros(1).to(rank)

            with torch.no_grad():
                for step, data in enumerate(dataloader_val):
                    data = data.to(rank)
                    model_kwargs, x_target = build_model_kwargs(data, flow.mode, cond_mask_cfg, tot_len_cfg)

                    mse = flow.calc_val_mse(x_start=x_target, model_kwargs=model_kwargs)  # [BN]
                    mse = global_mean_pool(mse, data.batch)  # [B]
                    val_mse_epoch += mse.sum()
                    counter += mse.size(0)

                    if flow.mode == 'cond':
                        gen = torch.Generator(device=x_target.device)
                        gen.manual_seed(config.train.seed + step)
                        init_noise = torch.randn(x_target.shape, generator=gen,
                                                 device=x_target.device, dtype=x_target.dtype)
                        x_out = flow.sample(shape=x_target.shape, model_kwargs=model_kwargs,
                                            noise=init_noise, progress=False)
                        dist_t = (x_out - x_target).square().sum(dim=1).sqrt()  # [BN, T_p]
                        dist_t = global_mean_pool(dist_t, data.batch)  # [B, T_p]
                        val_ade_epoch += dist_t.mean(dim=1).sum()
                        val_fde_epoch += dist_t[..., -1].sum()

            if world_size > 1:
                val_mse_epoch = gather_across_gpus(val_mse_epoch, reduce_placeholder).sum().item()
                val_ade_epoch = gather_across_gpus(val_ade_epoch, reduce_placeholder).sum().item()
                val_fde_epoch = gather_across_gpus(val_fde_epoch, reduce_placeholder).sum().item()
                counter = gather_across_gpus(counter, reduce_placeholder).sum().item()
            else:
                val_mse_epoch = val_mse_epoch.sum().item()
                val_ade_epoch = val_ade_epoch.sum().item()
                val_fde_epoch = val_fde_epoch.sum().item()
                counter = counter.sum().item()

            if rank == 0:
                val_mse_epoch = val_mse_epoch / counter
                if flow.mode == 'cond':
                    val_ade_epoch = val_ade_epoch / counter
                    val_fde_epoch = val_fde_epoch / counter
                    print(f'Val counter: {counter:.0f} | Val MSE: {val_mse_epoch:.5f} | '
                          f'Val ADE: {val_ade_epoch:.4f} | Val FDE: {val_fde_epoch:.4f} '
                          f'({flow.solver}, {flow.num_nfes()} NFE)')
                    wandb.log({"Val mse": val_mse_epoch, "Val ade": val_ade_epoch, "Val fde": val_fde_epoch},
                              commit=True)
                    primary_metric = val_ade_epoch
                else:
                    print(f'Val counter: {counter:.0f} | Val CFM MSE: {val_mse_epoch:.5f}')
                    wandb.log({"Val mse": val_mse_epoch}, commit=True)
                    primary_metric = val_mse_epoch

                if val_mse_epoch < best_val_mse:
                    best_val_mse = val_mse_epoch
                if primary_metric < best_val_metric:
                    best_val_metric = primary_metric
                    save_checkpoint(os.path.join(output_path, 'ckpt_best.pt'), velocity_network, optimizer,
                                    epoch, tot_step, best_val_metric, best_val_mse)

        # Save model
        if rank == 0 and config.train.save_model:
            if epoch % config.train.save_every_epoch == 0:
                save_checkpoint(os.path.join(output_path, f'ckpt_{epoch}.pt'), velocity_network, optimizer,
                                epoch, tot_step, best_val_metric, best_val_mse)
            save_checkpoint(os.path.join(output_path, 'ckpt_last.pt'), velocity_network, optimizer,
                            epoch, tot_step, best_val_metric, best_val_mse)

        if world_size > 1:
            dist.barrier()
        if rank == 0:
            progress_bar.update(1)

    # Start testing
    if config.train.final_test and flow.mode == 'cond':
        test_dataset = NBody(**config.data.test)
        if world_size > 1:
            sampler = DistributedSamplerNoDuplicate(test_dataset, shuffle=False, drop_last=False)
        else:
            sampler = None
        test_dataloader = DataLoader(test_dataset, batch_size=config.train.eval_batch_size // world_size,
                                     shuffle=False, sampler=sampler)

        model_ckpt_path = os.path.join(output_path, f'ckpt_{config.train.final_test_ckpt}.pt')
        ckpt = torch.load(model_ckpt_path, map_location=f'cuda:{rank}')
        target = velocity_network.module if hasattr(velocity_network, 'module') else velocity_network
        target.load_state_dict(ckpt['model'])
        velocity_network.eval()
        if rank == 0:
            print(f'Model loaded from {model_ckpt_path} | Solver={flow.solver} | '
                  f'Steps={flow.num_steps} | NFEs={flow.num_nfes()}')

        test_mse_epoch_all = []
        minADE_K_all, minFDE_K_all = [], []
        aveADE_K_all, aveFDE_K_all = [], []
        system_id_all = []
        reduce_placeholder = CatMetric()

        t_start = time.time()
        with torch.no_grad():
            for step, data in tqdm(enumerate(test_dataloader), disable=rank != 0):
                data = data.to(rank)
                model_kwargs, x_target = build_model_kwargs(data, flow.mode, cond_mask_cfg, tot_len_cfg)

                mse = flow.calc_val_mse(x_start=x_target, model_kwargs=model_kwargs)
                mse = global_mean_pool(mse, data.batch)
                test_mse_epoch_all.append(mse)

                ADE_K, FDE_K = [], []
                for k in range(config.train.K):
                    x_out = flow.sample(shape=x_target.shape, model_kwargs=model_kwargs, progress=False)
                    distance = (x_out - x_target).square().sum(dim=1).sqrt()  # [BN, T_p]
                    distance = global_mean_pool(distance, data.batch)  # [B, T_p]
                    ADE_K.append(distance.mean(dim=1))  # [B]
                    FDE_K.append(distance[..., -1])  # [B]

                ADE_K = torch.stack(ADE_K, dim=-1)  # [B, K]
                FDE_K = torch.stack(FDE_K, dim=-1)  # [B, K]
                minADE_K_all.append(ADE_K.min(dim=-1).values)
                minFDE_K_all.append(FDE_K.min(dim=-1).values)
                aveADE_K_all.append(ADE_K.mean(dim=-1))
                aveFDE_K_all.append(FDE_K.mean(dim=-1))
                system_id_all.append(data.system_id)

        elapsed = time.time() - t_start

        minADE_K_all = torch.cat(minADE_K_all, dim=0)
        minFDE_K_all = torch.cat(minFDE_K_all, dim=0)
        aveADE_K_all = torch.cat(aveADE_K_all, dim=0)
        aveFDE_K_all = torch.cat(aveFDE_K_all, dim=0)
        mse_all = torch.cat(test_mse_epoch_all, dim=0)
        system_id_all = torch.cat(system_id_all, dim=0)

        if world_size > 1:
            minADE_K_all = gather_across_gpus(minADE_K_all, reduce_placeholder)
            minFDE_K_all = gather_across_gpus(minFDE_K_all, reduce_placeholder)
            aveADE_K_all = gather_across_gpus(aveADE_K_all, reduce_placeholder)
            aveFDE_K_all = gather_across_gpus(aveFDE_K_all, reduce_placeholder)
            mse_all = gather_across_gpus(mse_all, reduce_placeholder)
            system_id_all = gather_across_gpus(system_id_all, reduce_placeholder)

        results = {
            f'minADE_{config.train.K}': minADE_K_all.mean().item(),
            f'minFDE_{config.train.K}': minFDE_K_all.mean().item(),
            f'aveADE_{config.train.K}': aveADE_K_all.mean().item(),
            f'aveFDE_{config.train.K}': aveFDE_K_all.mean().item(),
            'cfm_mse': mse_all.mean().item(),
            'solver': flow.solver,
            'num_steps': flow.num_steps,
            'nfes': flow.num_nfes(),
            'test_time_sec': elapsed,
            'system_id_range': [system_id_all.min().item(), system_id_all.max().item()],
        }

        if rank == 0:
            print(results)
            wandb.log({
                f'Test minADE_{config.train.K}': results[f'minADE_{config.train.K}'],
                f'Test minFDE_{config.train.K}': results[f'minFDE_{config.train.K}'],
                f'Test aveADE_{config.train.K}': results[f'aveADE_{config.train.K}'],
                f'Test aveFDE_{config.train.K}': results[f'aveFDE_{config.train.K}'],
                'Test cfm_mse': results['cfm_mse'],
            }, commit=True)

            save_path = os.path.join(output_path, 'results.pkl')
            save_results = {
                f'minADE_{config.train.K}': minADE_K_all.detach().cpu().numpy(),
                f'minFDE_{config.train.K}': minFDE_K_all.detach().cpu().numpy(),
                f'aveADE_{config.train.K}': aveADE_K_all.detach().cpu().numpy(),
                f'aveFDE_{config.train.K}': aveFDE_K_all.detach().cpu().numpy(),
                'cfm_mse': mse_all.detach().cpu().numpy(),
                'system_id': system_id_all.detach().cpu().numpy(),
                'solver': flow.solver,
                'num_steps': flow.num_steps,
                'nfes': flow.num_nfes(),
                'test_time_sec': elapsed,
            }
            with open(save_path, 'wb') as f:
                pickle.dump(save_results, f)
            print(f'Results saved to {save_path}')

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()
    if rank == 0:
        progress_bar.close()


def main():
    parser = argparse.ArgumentParser(description='GeoTFM (Geometric Trajectory Flow Matching)')
    parser.add_argument('--train_yaml_file', type=str, help='path of the train yaml file',
                        default='configs/nbody_fm_cond.yaml')
    parser.add_argument('--resume', type=str, default=None,
                        help='path to a full checkpoint to resume from')
    args = parser.parse_args()
    print(args)

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    print('Let\'s use', world_size, 'GPUs!')

    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group('nccl', rank=local_rank, world_size=world_size)
    run(local_rank, world_size, args)


if __name__ == '__main__':
    main()
